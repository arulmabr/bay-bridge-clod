"""
g3_10_262k_scan.py
-------------------
Try higher-resolution 262K SAEs on Gemma 3 1B-PT to see if a dedicated
Bay Bridge feature emerges at finer granularity.

The 16K SAEs (experiments g3_03, g3_04) showed composite features — Bay Bridge
decomposes into lexical "Bay" and "Bridge" components.  The 262K dictionaries
have 16x more features and *might* surface a specific composite feature.

Strategy:
  1. Load Gemma 3 1B-PT and cache residual-stream activations for three texts
     (Bay Bridge, Golden Gate Bridge, control).
  2. Attempt to load 262K SAEs at layer 22 (strongest semantic layer).
     If unavailable, fall back to 131K → 65K → 32K widths.
  3. For the widest SAE that loads, find top-50 features per token.
  4. Identify:
     - Composite candidates: features active on BOTH "Bay" AND "Bridge" tokens
     - Bay Bridge-specific features: activate on BB text but NOT GGB text
     - Shared SF features: activate on both
  5. Save results to data/gemma3_262k_scan.json.
  6. Print analysis: does higher resolution reveal a dedicated Bay Bridge feature?

Outputs:
    data/gemma3_262k_scan.json
"""

import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_262k_scan.json"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Device / dtype
# ---------------------------------------------------------------------------
from src.experiment_utils import detect_device

device = detect_device()
dtype = torch.bfloat16 if device == "mps" else torch.float32
print(f"Device : {device}")
print(f"Dtype  : {dtype}")

# ---------------------------------------------------------------------------
# 1. Load model
# ---------------------------------------------------------------------------
from sae_lens import SAE, HookedSAETransformer  # noqa: E402

print("\n[1/6] Loading Gemma 3 1B-PT ...")
t0 = time.time()
torch.manual_seed(42)
model = HookedSAETransformer.from_pretrained(
    "google/gemma-3-1b-pt", device=device, dtype=dtype,
)
print(f"  Model loaded in {time.time() - t0:.1f}s")
print(f"  n_layers = {model.cfg.n_layers}")

# ---------------------------------------------------------------------------
# 2. Run model on all texts and cache residual-stream activations
# ---------------------------------------------------------------------------
TEXTS = {
    "bay_bridge": "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay.",
    "ggb": "The Golden Gate Bridge is an iconic suspension bridge in San Francisco.",
    "control": "The weather today is sunny with a high of 72 degrees.",
}

# We only need layer 22 (and a few neighbors) for the SAE analysis
TARGET_LAYERS = [20, 21, 22, 23, 24]

print(f"\n[2/6] Running model on {len(TEXTS)} texts, caching layers {TARGET_LAYERS} ...")

text_data = {}  # text_key -> {tokens, str_tokens, cache}
for key, text in TEXTS.items():
    tokens = model.to_tokens(text, prepend_bos=True)
    str_tokens = model.to_str_tokens(text, prepend_bos=True)
    print(f"  {key}: {len(str_tokens)} tokens: {str_tokens}")

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: "hook_resid_post" in n,
        )

    text_data[key] = {
        "tokens": tokens,
        "str_tokens": str_tokens,
        "cache": cache,
    }

print("  Caching complete.")

# ---------------------------------------------------------------------------
# 3. Try loading higher-resolution SAEs
# ---------------------------------------------------------------------------
# GemmaScope-2 releases for 1B-PT residual stream
RELEASES = [
    "gemma-scope-2-1b-pt-res",
    "gemma-scope-2-1b-pt-res-all",
]

# Widths to try, from largest to smallest
WIDTHS = ["262k", "131k", "65k", "32k", "16k"]
L0_VARIANTS = ["l0_medium", "l0_small", "l0_big"]

TOP_K = 50  # top features per token

print(f"\n[3/6] Searching for highest-resolution SAE at layers {TARGET_LAYERS} ...")

loaded_saes = {}  # layer -> (sae, sae_id, release, width)

for layer in TARGET_LAYERS:
    found = False
    for width in WIDTHS:
        if found:
            break
        for release in RELEASES:
            if found:
                break
            for l0 in L0_VARIANTS:
                sae_id = f"layer_{layer}_width_{width}_{l0}"
                try:
                    t_load = time.time()
                    sae = SAE.from_pretrained(
                        release=release,
                        sae_id=sae_id,
                        device=device,
                    )
                    load_time = time.time() - t_load
                    d_sae = sae.cfg.d_sae
                    print(f"  SUCCESS: layer={layer}, {release} / {sae_id}, "
                          f"d_sae={d_sae}, load={load_time:.1f}s")
                    loaded_saes[layer] = (sae, sae_id, release, width)
                    found = True
                    break
                except Exception as e:
                    err_short = str(e)[:120]
                    print(f"    tried: {release} / {sae_id} -> FAILED ({err_short})")

if not loaded_saes:
    print("\n  ERROR: Could not load any SAE for any target layer.")
    print("  Saving error report and exiting.")
    error_output = {
        "metadata": {
            "model": "google/gemma-3-1b-pt",
            "target_layers": TARGET_LAYERS,
            "widths_tried": WIDTHS,
            "releases_tried": RELEASES,
            "error": "No SAE could be loaded for any target layer or width",
        },
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(error_output, f, indent=2)
    print(f"  Saved to {OUTPUT_PATH}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 4. Encode all texts with loaded SAEs
# ---------------------------------------------------------------------------
print(f"\n[4/6] Encoding {len(TEXTS)} texts with {len(loaded_saes)} SAEs (top-{TOP_K} features) ...")

# Results structure: layer -> text_key -> list of per-token records
all_results = {}

for layer, (sae, sae_id, release, width) in loaded_saes.items():
    all_results[layer] = {"sae_id": sae_id, "release": release, "width": width}

    hook_name = f"blocks.{layer}.hook_resid_post"

    for text_key in TEXTS:
        cache = text_data[text_key]["cache"]
        str_tokens = text_data[text_key]["str_tokens"]

        # Find the right cache key
        if hook_name in cache:
            acts = cache[hook_name]
        else:
            # Search for alternative
            acts = None
            for ck in sorted(cache.keys()):
                if f".{layer}." in ck and "resid" in ck:
                    acts = cache[ck]
                    break
            if acts is None:
                print(f"    WARNING: No cache for layer {layer}, text={text_key}")
                all_results[layer][text_key] = {"error": "no cache key found"}
                continue

        # Encode
        with torch.no_grad():
            acts_for_sae = acts
            if hasattr(sae, "W_enc") and sae.W_enc.dtype != acts.dtype:
                acts_for_sae = acts.to(sae.W_enc.dtype)
            feature_acts = sae.encode(acts_for_sae)

        # Extract top-K per token
        records = []
        for pos in range(feature_acts.shape[1]):
            topk_vals, topk_idxs = torch.topk(feature_acts[0, pos], TOP_K)
            for rank, (val, idx) in enumerate(zip(topk_vals.tolist(), topk_idxs.tolist())):
                if val <= 0:
                    continue
                records.append({
                    "token_pos": pos,
                    "token": str_tokens[pos],
                    "feature_idx": idx,
                    "activation": round(val, 4),
                    "rank": rank,
                })

        all_results[layer][text_key] = records
        print(f"    Layer {layer}, {text_key}: {len(records)} records")

    # Free SAE memory after processing all texts
    del sae
    if device == "mps":
        torch.mps.empty_cache()

# Remove actual SAE objects from loaded_saes (they're deleted)
sae_meta = {
    layer: {"sae_id": info[1], "release": info[2], "width": info[3]}
    for layer, info in loaded_saes.items()
}

# ---------------------------------------------------------------------------
# 5. Analysis
# ---------------------------------------------------------------------------
print(f"\n[5/6] Analyzing features ...")

analysis = {}

for layer in loaded_saes:
    layer_analysis = {"layer": layer, "sae_id": all_results[layer]["sae_id"],
                      "width": all_results[layer]["width"]}

    bb_records = all_results[layer].get("bay_bridge", [])
    ggb_records = all_results[layer].get("ggb", [])
    ctrl_records = all_results[layer].get("control", [])

    if isinstance(bb_records, dict) and "error" in bb_records:
        layer_analysis["error"] = bb_records["error"]
        analysis[layer] = layer_analysis
        continue

    # -- Feature sets --
    bb_features = set(r["feature_idx"] for r in bb_records if r["activation"] > 0)
    ggb_features = set(r["feature_idx"] for r in ggb_records if r["activation"] > 0)
    ctrl_features = set(r["feature_idx"] for r in ctrl_records if r["activation"] > 0)

    bb_only = bb_features - ggb_features - ctrl_features
    ggb_only = ggb_features - bb_features - ctrl_features
    shared_bb_ggb = bb_features & ggb_features
    shared_all = bb_features & ggb_features & ctrl_features

    layer_analysis["feature_counts"] = {
        "bb_total": len(bb_features),
        "ggb_total": len(ggb_features),
        "ctrl_total": len(ctrl_features),
        "bb_only": len(bb_only),
        "ggb_only": len(ggb_only),
        "shared_bb_ggb": len(shared_bb_ggb),
        "shared_all": len(shared_all),
    }

    # -- Find features active on "Bay" and "Bridge" tokens in BB text --
    bb_str_tokens = text_data["bay_bridge"]["str_tokens"]
    bay_positions = [i for i, t in enumerate(bb_str_tokens) if t.strip().lower() == "bay"]
    bridge_positions = [i for i, t in enumerate(bb_str_tokens) if t.strip().lower() == "bridge"]

    print(f"  Layer {layer}: Bay positions={bay_positions}, Bridge positions={bridge_positions}")

    bay_feature_acts = {}   # feature_idx -> max_activation on "Bay" tokens
    bridge_feature_acts = {}

    for r in bb_records:
        if r["token_pos"] in bay_positions:
            fid = r["feature_idx"]
            bay_feature_acts[fid] = max(bay_feature_acts.get(fid, 0), r["activation"])
        if r["token_pos"] in bridge_positions:
            fid = r["feature_idx"]
            bridge_feature_acts[fid] = max(bridge_feature_acts.get(fid, 0), r["activation"])

    # Composite candidates: active on BOTH Bay AND Bridge
    composite_features = set(bay_feature_acts.keys()) & set(bridge_feature_acts.keys())

    composite_list = []
    for fid in composite_features:
        composite_list.append({
            "feature_idx": fid,
            "bay_act": bay_feature_acts[fid],
            "bridge_act": bridge_feature_acts[fid],
            "combined": bay_feature_acts[fid] + bridge_feature_acts[fid],
            "in_ggb": fid in ggb_features,
            "in_ctrl": fid in ctrl_features,
        })
    composite_list.sort(key=lambda x: x["combined"], reverse=True)

    # Bay Bridge-specific composites: fire on Bay+Bridge but NOT in GGB
    bb_specific_composites = [c for c in composite_list if not c["in_ggb"]]

    layer_analysis["composite_candidates"] = composite_list[:30]
    layer_analysis["bb_specific_composites"] = bb_specific_composites[:20]
    layer_analysis["n_composite"] = len(composite_list)
    layer_analysis["n_bb_specific_composite"] = len(bb_specific_composites)

    # -- Top Bay-only features (active on Bay but not in GGB) --
    bay_only_features = []
    for fid, act in sorted(bay_feature_acts.items(), key=lambda x: x[1], reverse=True):
        if fid not in ggb_features:
            bay_only_features.append({"feature_idx": fid, "activation": act,
                                       "in_ctrl": fid in ctrl_features})
    layer_analysis["bay_only_top10"] = bay_only_features[:10]

    # -- Top Bridge-only features (active on Bridge but not in GGB) --
    bridge_only_features = []
    for fid, act in sorted(bridge_feature_acts.items(), key=lambda x: x[1], reverse=True):
        if fid not in ggb_features:
            bridge_only_features.append({"feature_idx": fid, "activation": act,
                                          "in_ctrl": fid in ctrl_features})
    layer_analysis["bridge_only_top10"] = bridge_only_features[:10]

    # -- GGB "Bridge" token features for comparison --
    ggb_str_tokens = text_data["ggb"]["str_tokens"]
    ggb_bridge_positions = [i for i, t in enumerate(ggb_str_tokens) if t.strip().lower() == "bridge"]

    ggb_bridge_feature_acts = {}
    for r in ggb_records:
        if r["token_pos"] in ggb_bridge_positions:
            fid = r["feature_idx"]
            ggb_bridge_feature_acts[fid] = max(ggb_bridge_feature_acts.get(fid, 0), r["activation"])

    # Features shared between BB's "Bridge" and GGB's "Bridge"
    shared_bridge_features = set(bridge_feature_acts.keys()) & set(ggb_bridge_feature_acts.keys())
    shared_bridge_list = []
    for fid in shared_bridge_features:
        shared_bridge_list.append({
            "feature_idx": fid,
            "bb_bridge_act": bridge_feature_acts[fid],
            "ggb_bridge_act": ggb_bridge_feature_acts[fid],
        })
    shared_bridge_list.sort(key=lambda x: x["bb_bridge_act"] + x["ggb_bridge_act"], reverse=True)
    layer_analysis["shared_bridge_features"] = shared_bridge_list[:15]

    # BB "Bridge" features NOT in GGB "Bridge"
    bb_bridge_unique = set(bridge_feature_acts.keys()) - set(ggb_bridge_feature_acts.keys())
    bb_bridge_unique_list = [
        {"feature_idx": fid, "activation": bridge_feature_acts[fid]}
        for fid in bb_bridge_unique
    ]
    bb_bridge_unique_list.sort(key=lambda x: x["activation"], reverse=True)
    layer_analysis["bb_bridge_unique_features"] = bb_bridge_unique_list[:15]

    analysis[layer] = layer_analysis

# ---------------------------------------------------------------------------
# 6. Save results
# ---------------------------------------------------------------------------
print(f"\n[6/6] Saving results to {OUTPUT_PATH} ...")

output = {
    "metadata": {
        "model": "google/gemma-3-1b-pt",
        "texts": TEXTS,
        "target_layers": TARGET_LAYERS,
        "widths_tried": WIDTHS,
        "top_k": TOP_K,
        "device": device,
        "sae_loaded": {str(k): v for k, v in sae_meta.items()},
    },
    "text_tokens": {
        key: text_data[key]["str_tokens"]
        for key in TEXTS
    },
    "analysis": {str(k): v for k, v in analysis.items()},
    "raw_records": {
        str(layer): {
            text_key: all_results[layer].get(text_key, [])
            for text_key in TEXTS
        }
        for layer in loaded_saes
    },
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)
print(f"  Saved.")

# ---------------------------------------------------------------------------
# 7. Print summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("HIGHER-RESOLUTION SAE SCAN: RESULTS SUMMARY")
print("=" * 80)

for layer in sorted(analysis.keys()):
    a = analysis[layer]
    print(f"\n--- Layer {layer} ({a.get('width', '?')} SAE: {a.get('sae_id', '?')}) ---")

    if "error" in a:
        print(f"  ERROR: {a['error']}")
        continue

    fc = a["feature_counts"]
    print(f"  Feature counts: BB={fc['bb_total']}, GGB={fc['ggb_total']}, CTRL={fc['ctrl_total']}")
    print(f"  BB-only={fc['bb_only']}, GGB-only={fc['ggb_only']}, "
          f"Shared(BB,GGB)={fc['shared_bb_ggb']}, Shared(all)={fc['shared_all']}")

    print(f"\n  Composite candidates (Bay+Bridge): {a['n_composite']}")
    for c in a.get("composite_candidates", [])[:10]:
        marker = " ** BB-SPECIFIC" if not c["in_ggb"] else " (also in GGB)"
        ctrl_mark = " [also in ctrl]" if c["in_ctrl"] else ""
        print(f"    Feature {c['feature_idx']:>6}: Bay={c['bay_act']:.3f}, "
              f"Bridge={c['bridge_act']:.3f}, combined={c['combined']:.3f}{marker}{ctrl_mark}")

    print(f"\n  BB-specific composites (Bay+Bridge, NOT in GGB): {a['n_bb_specific_composite']}")
    for c in a.get("bb_specific_composites", [])[:5]:
        ctrl_mark = " [also in ctrl]" if c["in_ctrl"] else ""
        print(f"    Feature {c['feature_idx']:>6}: Bay={c['bay_act']:.3f}, "
              f"Bridge={c['bridge_act']:.3f}, combined={c['combined']:.3f}{ctrl_mark}")

    print(f"\n  Bay-only features (not in GGB):")
    for f_info in a.get("bay_only_top10", [])[:5]:
        print(f"    Feature {f_info['feature_idx']:>6}: act={f_info['activation']:.3f}")

    print(f"\n  BB Bridge vs GGB Bridge (unique to BB 'Bridge'):")
    for f_info in a.get("bb_bridge_unique_features", [])[:5]:
        print(f"    Feature {f_info['feature_idx']:>6}: act={f_info['activation']:.3f}")

    print(f"\n  Shared Bridge features (BB 'Bridge' & GGB 'Bridge'):")
    for f_info in a.get("shared_bridge_features", [])[:5]:
        print(f"    Feature {f_info['feature_idx']:>6}: BB={f_info['bb_bridge_act']:.3f}, "
              f"GGB={f_info['ggb_bridge_act']:.3f}")

# ---------------------------------------------------------------------------
# Final verdict
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("VERDICT: Does higher resolution reveal a dedicated Bay Bridge feature?")
print("=" * 80)

any_dedicated = False
for layer in sorted(analysis.keys()):
    a = analysis[layer]
    bb_spec = a.get("bb_specific_composites", [])
    if bb_spec:
        # A "dedicated Bay Bridge feature" would fire on both Bay and Bridge
        # with reasonable activation, and NOT fire on GGB or control text
        strong_candidates = [
            c for c in bb_spec
            if c["bay_act"] > 0.5 and c["bridge_act"] > 0.5 and not c["in_ctrl"]
        ]
        if strong_candidates:
            any_dedicated = True
            print(f"\n  Layer {layer}: FOUND {len(strong_candidates)} strong BB-specific "
                  f"composite feature(s)!")
            for c in strong_candidates[:5]:
                print(f"    Feature {c['feature_idx']}: Bay={c['bay_act']:.3f}, "
                      f"Bridge={c['bridge_act']:.3f}")
            print("  --> This suggests a dedicated Bay Bridge feature MAY exist at "
                  f"{a.get('width', '?')} resolution!")

if not any_dedicated:
    # Check for weaker candidates
    weak_found = False
    for layer in sorted(analysis.keys()):
        a = analysis[layer]
        bb_spec = a.get("bb_specific_composites", [])
        if bb_spec:
            weak_candidates = [c for c in bb_spec if not c["in_ctrl"]]
            if weak_candidates:
                weak_found = True
                best = weak_candidates[0]
                print(f"\n  Layer {layer}: Weak BB-specific composite: "
                      f"Feature {best['feature_idx']} "
                      f"(Bay={best['bay_act']:.3f}, Bridge={best['bridge_act']:.3f})")

    if not weak_found:
        print("\n  NO dedicated Bay Bridge feature found at any resolution.")
        print("  Bay Bridge continues to decompose into separate 'Bay' and 'Bridge'")
        print("  lexical features, even at higher SAE granularity.")

    print("\n  INTERPRETATION:")
    widths_loaded = set(a.get("width", "?") for a in analysis.values())
    print(f"  SAE widths tested: {widths_loaded}")
    print("  The Bay Bridge representation in Gemma 3 1B appears to be fundamentally")
    print("  compositional — built from separate Bay and Bridge features rather than")
    print("  having a dedicated multi-token concept feature.")
    print("  This is consistent with the 16K results from experiments g3_03/g3_04.")

# Comparison with 16K
print("\n" + "-" * 80)
print("COMPARISON WITH 16K SAE RESULTS:")
print("-" * 80)
print("  16K SAEs (g3_03, g3_04): Bay Bridge = composite of Bay + Bridge features")
print("  Higher-res SAEs (this experiment): see analysis above")
for layer in sorted(analysis.keys()):
    a = analysis[layer]
    fc = a.get("feature_counts", {})
    if fc:
        print(f"  Layer {layer} ({a.get('width', '?')}): "
              f"{fc.get('bb_only', '?')} BB-only features, "
              f"{a.get('n_composite', '?')} composite candidates, "
              f"{a.get('n_bb_specific_composite', '?')} BB-specific composites")

print("\nDone.")
