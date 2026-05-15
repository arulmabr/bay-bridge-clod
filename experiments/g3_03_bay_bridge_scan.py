"""
g3_03_bay_bridge_scan.py
------------------------
Local Bay Bridge feature scan on Gemma 3 1B-PT across all 26 layers
using GemmaScope 2 SAEs (16K residual stream dictionaries).

This is the Gemma 3 equivalent of experiment 02 (which used the
Neuronpedia API against Gemma 2 2B).  Here we run everything locally:
  1.  Load Gemma 3 1B-PT via HookedSAETransformer.
  2.  Run the Bay Bridge sentence and cache residual-stream activations.
  3.  For each of the 26 layers, load the GemmaScope 2 16K SAE and
      encode the cached activations to obtain per-token feature
      activations.
  4.  Record top-10 features per token per layer.
  5.  Save results to data/gemma3_bay_bridge_scan.json.
  6.  Print a summary highlighting Bay/Bridge tokens, composite features,
      and a comparison note vs Gemma 2 2B.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_bay_bridge_scan.json"

# ---------------------------------------------------------------------------
# Device / dtype
# ---------------------------------------------------------------------------
from src.experiment_utils import detect_device

device = detect_device()
torch.manual_seed(42)
dtype = torch.bfloat16 if device == "mps" else torch.float32
print(f"Device : {device}")
print(f"Dtype  : {dtype}")

# ---------------------------------------------------------------------------
# 1. Load model
# ---------------------------------------------------------------------------
from sae_lens import SAE, HookedSAETransformer  # noqa: E402

print("\n[1/4] Loading Gemma 3 1B-PT …")
t0 = time.time()
model = HookedSAETransformer.from_pretrained(
    "google/gemma-3-1b-pt", device=device, dtype=dtype,
)
print(f"  Model loaded in {time.time() - t0:.1f}s")
print(f"  n_layers = {model.cfg.n_layers}")

NUM_LAYERS = model.cfg.n_layers  # should be 26

# ---------------------------------------------------------------------------
# 2. Run model and cache residual-stream activations
# ---------------------------------------------------------------------------
TEXT = "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay."

print(f"\n[2/4] Running model on: {TEXT!r}")
tokens = model.to_tokens(TEXT, prepend_bos=True)
str_tokens = model.to_str_tokens(TEXT, prepend_bos=True)
print(f"  Tokens ({len(str_tokens)}): {str_tokens}")

with torch.no_grad():
    _, cache = model.run_with_cache(
        tokens,
        names_filter=lambda n: "hook_resid_post" in n,
    )

# Show available cache keys
cache_keys = sorted(cache.keys())
print(f"  Cached {len(cache_keys)} activations:")
for k in cache_keys[:5]:
    print(f"    {k}  shape={cache[k].shape}")
if len(cache_keys) > 5:
    print(f"    … and {len(cache_keys) - 5} more")

# ---------------------------------------------------------------------------
# 3. Scan all layers with GemmaScope 2 SAEs
# ---------------------------------------------------------------------------
RELEASE = "gemma-scope-2-1b-pt-res-all"
TOP_K = 10

# Preferred SAE id patterns to try, in order
SAE_ID_PATTERNS = [
    "layer_{layer}_width_16k_l0_big",
    "layer_{layer}_width_16k_l0_small",
]

print(f"\n[3/4] Scanning {NUM_LAYERS} layers with {RELEASE} …")

all_records: list[dict] = []
layer_stats: dict[int, dict] = {}  # layer -> {sae_id, n_records, load_time, encode_time}

for layer in range(NUM_LAYERS):
    # --- find the right hook name in the cache ---
    hook_name = f"blocks.{layer}.hook_resid_post"
    if hook_name not in cache:
        # try to find an alternative
        found = False
        for candidate in cache_keys:
            if f".{layer}." in candidate and "resid" in candidate:
                hook_name = candidate
                found = True
                break
        if not found:
            print(f"  Layer {layer:>2}: no matching cache key — skipping")
            continue

    acts = cache[hook_name]  # shape [1, seq_len, d_model]

    # --- try loading SAE ---
    sae = None
    sae_id_used = None
    for pattern in SAE_ID_PATTERNS:
        sae_id = pattern.format(layer=layer)
        try:
            t_load = time.time()
            sae = SAE.from_pretrained(
                release=RELEASE,
                sae_id=sae_id,
                device=device,
            )
            load_time = time.time() - t_load
            sae_id_used = sae_id
            break
        except Exception:
            continue

    if sae is None:
        print(f"  Layer {layer:>2}: could not load any SAE — skipping")
        continue

    # --- encode ---
    t_enc = time.time()
    with torch.no_grad():
        # SAE may expect float32 on certain devices; convert as needed
        acts_for_sae = acts
        if hasattr(sae, "W_enc") and sae.W_enc.dtype != acts.dtype:
            acts_for_sae = acts.to(sae.W_enc.dtype)
        feature_acts = sae.encode(acts_for_sae)
    encode_time = time.time() - t_enc

    # --- top-K features per token position ---
    n_records = 0
    for pos in range(feature_acts.shape[1]):
        topk_vals, topk_idxs = torch.topk(feature_acts[0, pos], TOP_K)
        for rank, (val, idx) in enumerate(zip(topk_vals.tolist(), topk_idxs.tolist())):
            if val <= 0:
                continue  # skip zero/negative activations
            all_records.append({
                "layer": layer,
                "sae_id": sae_id_used,
                "token_pos": pos,
                "token": str_tokens[pos],
                "feature_idx": idx,
                "activation": round(val, 4),
                "rank": rank,
            })
            n_records += 1

    layer_stats[layer] = {
        "sae_id": sae_id_used,
        "n_records": n_records,
        "load_time": round(load_time, 2),
        "encode_time": round(encode_time, 4),
    }

    print(f"  Layer {layer:>2}: {n_records:>4} records  "
          f"(SAE={sae_id_used}, load={load_time:.1f}s, enc={encode_time:.3f}s)")

    # free SAE memory
    del sae
    if device == "mps":
        torch.mps.empty_cache()

# ---------------------------------------------------------------------------
# 4. Save results
# ---------------------------------------------------------------------------
print(f"\n[4/4] Saving {len(all_records)} records to {OUTPUT_PATH} …")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

output = {
    "metadata": {
        "text": TEXT,
        "model": "google/gemma-3-1b-pt",
        "sae_release": RELEASE,
        "num_layers_scanned": len(layer_stats),
        "num_layers_total": NUM_LAYERS,
        "top_k": TOP_K,
        "tokens": str_tokens,
        "device": device,
    },
    "layer_stats": {str(k): v for k, v in layer_stats.items()},
    "records": all_records,
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)
print(f"  Saved.")

# ---------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("SUMMARY: Top 5 features per layer (by max activation)")
print("=" * 80)

layer_records = defaultdict(list)
for r in all_records:
    layer_records[r["layer"]].append(r)

for layer in range(NUM_LAYERS):
    recs = layer_records.get(layer, [])
    if not recs:
        print(f"\nLayer {layer:>2}: NO DATA")
        continue

    # Best feature per unique feature_idx (keep highest activation)
    feat_best: dict[int, dict] = {}
    for r in recs:
        fid = r["feature_idx"]
        if fid not in feat_best or r["activation"] > feat_best[fid]["activation"]:
            feat_best[fid] = r

    top5 = sorted(feat_best.values(), key=lambda x: x["activation"], reverse=True)[:5]

    print(f"\nLayer {layer:>2}:")
    for r in top5:
        tok_lower = r["token"].strip().lower()
        marker = " <-- BAY/BRIDGE" if tok_lower in ("bay", "bridge") else ""
        print(f"  Feature {r['feature_idx']:>6}  act={r['activation']:8.3f}  "
              f"token={r['token']!r:>15} (pos {r['token_pos']}){marker}")

# ---------------------------------------------------------------------------
# Bay / Bridge focused analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("FEATURES ACTIVATING ON 'Bay' OR 'Bridge' TOKENS")
print("=" * 80)

bay_bridge_records = [
    r for r in all_records
    if r["token"].strip().lower() in ("bay", "bridge")
]

if not bay_bridge_records:
    print("  (none found)")
else:
    # Group by (layer, feature_idx), keep max activation
    bb_best: dict[tuple, dict] = {}
    for r in bay_bridge_records:
        key = (r["layer"], r["feature_idx"])
        if key not in bb_best or r["activation"] > bb_best[key]["activation"]:
            bb_best[key] = r

    bb_sorted = sorted(bb_best.values(), key=lambda x: x["activation"], reverse=True)

    print(f"  Found {len(bb_sorted)} (layer, feature) pairs on Bay/Bridge tokens.\n")
    print(f"  {'Layer':>5}  {'Feature':>8}  {'Activation':>10}  {'Token':>10}")
    print(f"  {'-----':>5}  {'-------':>8}  {'----------':>10}  {'-----':>10}")
    for r in bb_sorted[:50]:
        print(f"  {r['layer']:>5}  {r['feature_idx']:>8}  {r['activation']:>10.3f}  {r['token']!r:>10}")

# ---------------------------------------------------------------------------
# Composite features: fire on BOTH "Bay" and "Bridge"
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("COMPOSITE FEATURES: fire on BOTH 'Bay' AND 'Bridge' tokens")
print("=" * 80)

# Build sets of (layer, feature_idx) per token
bay_features: dict[tuple, float] = {}   # (layer, feat) -> max_act
bridge_features: dict[tuple, float] = {}

for r in bay_bridge_records:
    tok = r["token"].strip().lower()
    key = (r["layer"], r["feature_idx"])
    if tok == "bay":
        bay_features[key] = max(bay_features.get(key, 0), r["activation"])
    elif tok == "bridge":
        bridge_features[key] = max(bridge_features.get(key, 0), r["activation"])

composite_keys = set(bay_features.keys()) & set(bridge_features.keys())

if not composite_keys:
    print("  (none found — no single feature fires on both Bay and Bridge)")
else:
    composite_list = []
    for key in composite_keys:
        layer, feat = key
        composite_list.append({
            "layer": layer,
            "feature_idx": feat,
            "bay_act": bay_features[key],
            "bridge_act": bridge_features[key],
            "combined": bay_features[key] + bridge_features[key],
        })
    composite_list.sort(key=lambda x: x["combined"], reverse=True)

    print(f"  Found {len(composite_list)} composite features.\n")
    print(f"  {'Layer':>5}  {'Feature':>8}  {'Bay act':>10}  {'Bridge act':>10}  {'Combined':>10}")
    print(f"  {'-----':>5}  {'-------':>8}  {'----------':>10}  {'----------':>10}  {'--------':>10}")
    for c in composite_list[:30]:
        print(f"  {c['layer']:>5}  {c['feature_idx']:>8}  {c['bay_act']:>10.3f}  "
              f"{c['bridge_act']:>10.3f}  {c['combined']:>10.3f}")

# ---------------------------------------------------------------------------
# Cross-layer features (same feature idx active across layers)
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("CROSS-LAYER FEATURES (same feature_idx in top-K of multiple layers)")
print("=" * 80)

feat_across_layers: dict[int, list] = defaultdict(list)
for r in all_records:
    feat_across_layers[r["feature_idx"]].append(r)

multi_layer_feats = {
    fid: entries
    for fid, entries in feat_across_layers.items()
    if len(set(e["layer"] for e in entries)) >= 2
}

if not multi_layer_feats:
    print("  (none found)")
else:
    ranked = sorted(
        multi_layer_feats.items(),
        key=lambda kv: (len(set(e["layer"] for e in kv[1])),
                        max(e["activation"] for e in kv[1])),
        reverse=True,
    )
    for fid, entries in ranked[:20]:
        layers_set = sorted(set(e["layer"] for e in entries))
        max_act = max(e["activation"] for e in entries)
        best = max(entries, key=lambda e: e["activation"])
        print(f"  Feature {fid:>6}: {len(layers_set)} layers {layers_set}, "
              f"max_act={max_act:.3f}, best_token={best['token']!r}")

# ---------------------------------------------------------------------------
# Comparison note vs Gemma 2 2B
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("COMPARISON NOTE: Gemma 3 1B-PT vs Gemma 2 2B")
print("=" * 80)

# Summarize where strongest Bay/Bridge activations occur
if bay_bridge_records:
    layer_max_act: dict[int, float] = {}
    for r in bay_bridge_records:
        layer_max_act[r["layer"]] = max(layer_max_act.get(r["layer"], 0), r["activation"])

    sorted_layers = sorted(layer_max_act.items(), key=lambda x: x[1], reverse=True)
    top_layers = [l for l, _ in sorted_layers[:5]]
    bottom_layers = [l for l, _ in sorted_layers[-5:]]

    print(f"  Gemma 3 1B: Strongest Bay/Bridge layers: {top_layers}")
    print(f"  Gemma 3 1B: Weakest  Bay/Bridge layers: {bottom_layers}")
    print()
    print("  In Gemma 2 2B (experiment 02), layers 18-25 had the strongest")
    print("  semantic features for Bay/Bridge tokens via the Neuronpedia API.")
    print()
    print("  Layer-by-layer max Bay/Bridge activation (Gemma 3 1B):")
    for layer, max_a in sorted_layers:
        bar = "#" * int(max_a * 2)
        print(f"    Layer {layer:>2}: {max_a:>8.3f}  {bar}")
else:
    print("  No Bay/Bridge records to compare.")

print("\nDone.")
