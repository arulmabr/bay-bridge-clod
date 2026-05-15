"""
02_bay_bridge_topk_scan.py
--------------------------
Scan Bay Bridge text across ALL 26 layers of Gemma 2 2B using
Neuronpedia's search-topk-by-token API.

For each layer (0-25), retrieves top-20 features per token position,
saves full results, and prints a summary highlighting Bay/Bridge tokens
and cross-layer features.
"""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("NEURONPEDIA_API_KEY")
if not API_KEY:
    raise RuntimeError("NEURONPEDIA_API_KEY not found in .env")

API_URL = "https://www.neuronpedia.org/api/search-topk-by-token"
HEADERS = {"X-Api-Key": API_KEY, "Content-Type": "application/json"}

TEXT = "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay."
MODEL_ID = "gemma-2-2b"
NUM_LAYERS = 26
NUM_RESULTS = 20
DELAY_SECONDS = 1
MAX_RETRIES = 3

OUTPUT_PATH = PROJECT_ROOT / "data" / "bay_bridge_topk_all_layers.json"


# ---------------------------------------------------------------------------
# Helper: query one layer with retry logic
# ---------------------------------------------------------------------------
def query_layer(layer: int) -> dict:
    """POST to Neuronpedia topk-by-token for a single layer. Retries up to
    MAX_RETRIES times on 500 errors with exponential backoff."""
    source = f"{layer}-gemmascope-res-16k"
    payload = {
        "modelId": MODEL_ID,
        "source": source,
        "text": TEXT,
        "numResults": NUM_RESULTS,
        "ignoreBos": True,
        "densityThreshold": 0.01,
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(API_URL, headers=HEADERS, json=payload, timeout=60)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code >= 500:
                wait = 2 ** attempt
                print(f"  [retry] Layer {layer}: HTTP {resp.status_code}, "
                      f"waiting {wait}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
            else:
                print(f"  [error] Layer {layer}: HTTP {resp.status_code} - {resp.text[:200]}")
                return {"error": resp.status_code, "detail": resp.text[:500]}
        except requests.exceptions.RequestException as exc:
            wait = 2 ** attempt
            print(f"  [retry] Layer {layer}: {exc}, waiting {wait}s "
                  f"(attempt {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)

    print(f"  [fail] Layer {layer}: exhausted {MAX_RETRIES} retries")
    return {"error": "max_retries_exceeded"}


# ---------------------------------------------------------------------------
# Parse a single layer response
# ---------------------------------------------------------------------------
def parse_layer_response(layer: int, data: dict) -> list[dict]:
    """Return a flat list of {layer, token_pos, token, feature_index, activation}."""
    records = []
    if "error" in data:
        return records

    # The response is a list of token results; each item has token info and
    # a list of top features.
    results = data if isinstance(data, list) else data.get("results", data.get("tokens", []))

    for token_entry in results:
        # Adapt to possible response shapes
        if isinstance(token_entry, dict):
            token_str = token_entry.get("token", "")
            token_pos = token_entry.get("position", token_entry.get("index", None))
            features = token_entry.get("topFeatures", token_entry.get("features", []))
        else:
            continue

        for feat in features:
            if isinstance(feat, dict):
                feat_index = feat.get("featureIndex", feat.get("feature_index", feat.get("index", "?")))
                activation = feat.get("activationValue", feat.get("activation_value", feat.get("activation", 0)))
            else:
                continue

            records.append({
                "layer": layer,
                "token_pos": token_pos,
                "token": token_str,
                "feature_index": feat_index,
                "activation": float(activation),
            })

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Text: {TEXT!r}")
    print(f"Model: {MODEL_ID}")
    print(f"Scanning layers 0-{NUM_LAYERS - 1} ({NUM_LAYERS} total)\n")

    all_raw = {}       # layer -> raw JSON response
    all_records = []   # flat list of parsed records

    for layer in range(NUM_LAYERS):
        print(f"Querying layer {layer:>2}/{NUM_LAYERS - 1} ...", end=" ", flush=True)
        data = query_layer(layer)
        all_raw[str(layer)] = data

        records = parse_layer_response(layer, data)
        all_records.extend(records)
        print(f"got {len(records)} feature-token activations")

        if layer < NUM_LAYERS - 1:
            time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # Save full results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(
            {
                "metadata": {
                    "text": TEXT,
                    "model": MODEL_ID,
                    "num_layers": NUM_LAYERS,
                    "num_results_per_token": NUM_RESULTS,
                    "density_threshold": 0.01,
                },
                "raw_responses": all_raw,
                "parsed_records": all_records,
            },
            f,
            indent=2,
        )
    print(f"\nFull results saved to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Summary: top 5 features per layer by max activation
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SUMMARY: Top 5 features per layer (by max activation)")
    print("=" * 80)

    layer_records = defaultdict(list)
    for r in all_records:
        layer_records[r["layer"]].append(r)

    # Track features across layers for cross-layer analysis
    feature_layers = defaultdict(list)  # feature_index -> list of (layer, max_activation, token)

    for layer in range(NUM_LAYERS):
        recs = layer_records.get(layer, [])
        if not recs:
            print(f"\nLayer {layer:>2}: NO DATA")
            continue

        # Group by feature, keep max activation
        feat_best = {}
        for r in recs:
            fid = r["feature_index"]
            if fid not in feat_best or r["activation"] > feat_best[fid]["activation"]:
                feat_best[fid] = r

        top5 = sorted(feat_best.values(), key=lambda x: x["activation"], reverse=True)[:5]

        print(f"\nLayer {layer:>2}:")
        for r in top5:
            marker = ""
            tok_lower = r["token"].strip().lower()
            if tok_lower in ("bay", "bridge"):
                marker = " <-- BAY/BRIDGE"
            print(f"  Feature {r['feature_index']:>6}  act={r['activation']:8.3f}  "
                  f"token={r['token']!r:>15} (pos {r['token_pos']}){marker}")

            feature_layers[r["feature_index"]].append(
                (layer, r["activation"], r["token"])
            )

    # ------------------------------------------------------------------
    # Highlight features that activate on "Bay" or "Bridge"
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FEATURES ACTIVATING STRONGLY ON 'Bay' OR 'Bridge' TOKENS")
    print("=" * 80)

    bay_bridge_records = [
        r for r in all_records
        if r["token"].strip().lower() in ("bay", "bridge")
    ]

    if not bay_bridge_records:
        print("  (none found)")
    else:
        # Group by (layer, feature) and show max activation
        bb_best = {}
        for r in bay_bridge_records:
            key = (r["layer"], r["feature_index"])
            if key not in bb_best or r["activation"] > bb_best[key]["activation"]:
                bb_best[key] = r

        bb_sorted = sorted(bb_best.values(), key=lambda x: x["activation"], reverse=True)

        print(f"  Found {len(bb_sorted)} (layer, feature) pairs activating on Bay/Bridge.\n")
        print(f"  {'Layer':>5}  {'Feature':>8}  {'Activation':>10}  {'Token':>10}")
        print(f"  {'-----':>5}  {'-------':>8}  {'----------':>10}  {'-----':>10}")
        for r in bb_sorted[:40]:  # show top 40
            print(f"  {r['layer']:>5}  {r['feature_index']:>8}  {r['activation']:>10.3f}  {r['token']!r:>10}")

    # ------------------------------------------------------------------
    # Cross-layer features (appear in top-5 of 2+ layers)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("CROSS-LAYER FEATURES (appearing in top-5 of multiple layers)")
    print("=" * 80)

    # Rebuild from ALL records, not just top-5
    feature_all_layers = defaultdict(list)
    for r in all_records:
        feature_all_layers[r["feature_index"]].append(
            (r["layer"], r["activation"], r["token"])
        )

    # Only keep features that appear in 2+ distinct layers
    multi_layer_feats = {
        fid: entries
        for fid, entries in feature_all_layers.items()
        if len(set(e[0] for e in entries)) >= 2
    }

    if not multi_layer_feats:
        print("  (none found)")
    else:
        # Sort by number of layers descending, then max activation
        ranked = sorted(
            multi_layer_feats.items(),
            key=lambda kv: (len(set(e[0] for e in kv[1])),
                            max(e[1] for e in kv[1])),
            reverse=True,
        )
        for fid, entries in ranked[:20]:
            layers_set = sorted(set(e[0] for e in entries))
            max_act = max(e[1] for e in entries)
            best_token = max(entries, key=lambda e: e[1])[2]
            print(f"  Feature {fid:>6}: {len(layers_set)} layers {layers_set}, "
                  f"max_act={max_act:.3f}, best_token={best_token!r}")

    print("\nDone.")


if __name__ == "__main__":
    main()
