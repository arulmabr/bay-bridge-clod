"""
Experiment 06: Control Text Top-K Scan (Baseline)
==================================================
Scan CONTROL (unrelated) text through Neuronpedia's search-topk-by-token API
across key layers of Gemma 2 2B. This establishes a baseline so we can identify
which SAE features are Bay Bridge-specific vs. generally active.

Control texts:
  1. "The weather today is sunny with a high of 72 degrees Fahrenheit."
  2. "Python is a popular programming language for data science and machine learning."

Outputs:
    data/control_topk_scan.json — full API results for every text x layer combo
    (stdout) — summary of top features per layer + discriminative comparison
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
MODEL_ID = "gemma-2-2b"

LAYERS = [5, 10, 12, 15, 18, 20, 21, 22, 25]

CONTROL_TEXTS = [
    "The weather today is sunny with a high of 72 degrees Fahrenheit.",
    "Python is a popular programming language for data science and machine learning.",
]

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

NUM_RESULTS = 20
DELAY_SECONDS = 1.5
MAX_RETRIES = 3
RETRY_BACKOFF = 3.0  # seconds, multiplied by retry number

OUTPUT_PATH = PROJECT_ROOT / "data" / "control_topk_scan.json"
BAY_BRIDGE_PATH = PROJECT_ROOT / "data" / "bay_bridge_topk_all_layers.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_source(layer: int) -> str:
    """Build the GemmaScope SAE source string for a given layer."""
    return f"{layer}-gemmascope-res-16k"


def query_topk(text: str, layer: int) -> dict:
    """
    POST to Neuronpedia search-topk-by-token for one text x layer.
    Returns the parsed JSON response.
    Retries on transient errors with exponential backoff.
    """
    payload = {
        "modelId": MODEL_ID,
        "source": make_source(layer),
        "text": text,
        "numResults": NUM_RESULTS,
        "ignoreBos": True,
        "densityThreshold": 0.01,
    }

    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                API_URL, headers=HEADERS, json=payload, timeout=60
            )
            resp.raise_for_status()
            return resp.json()
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    [retry {attempt}/{MAX_RETRIES}] {exc} — waiting {wait:.1f}s")
                time.sleep(wait)
            else:
                print(f"    [FAILED after {MAX_RETRIES} retries] {exc}")
    # Return an error marker so the rest of the scan can continue
    return {"error": str(last_exc)}


def extract_features_from_response(resp: dict) -> list[dict]:
    """
    Pull out a flat list of {feature_index, activation, token} dicts
    from a Neuronpedia topk response.

    Actual response shape from the API:
        {
          "source": "...",
          "results": [
            {
              "position": 0,
              "token": "The",
              "topFeatures": [
                { "activationValue": 17.125, "featureIndex": 12715, "feature": { ... } },
                ...
              ]
            },
            ...
          ]
        }
    """
    features = []
    results = resp if isinstance(resp, list) else resp.get("results", [])
    if not isinstance(results, list):
        return features

    for token_entry in results:
        if not isinstance(token_entry, dict):
            continue
        token_str = token_entry.get("token", "")
        # Primary key: topFeatures; fallback to alternatives
        feats = (
            token_entry.get("topFeatures")
            or token_entry.get("features")
            or token_entry.get("top_features")
            or []
        )
        if not isinstance(feats, list):
            continue
        for f in feats:
            if not isinstance(f, dict):
                continue
            fidx = (
                f.get("featureIndex")
                or f.get("feature_index")
                or f.get("index")
            )
            act = (
                f.get("activationValue")
                or f.get("activation_value")
                or f.get("activation")
                or 0
            )
            # Convert string feature index to int if needed
            if isinstance(fidx, str) and fidx.isdigit():
                fidx = int(fidx)
            features.append({
                "feature_index": fidx,
                "activation": act,
                "token": token_str,
            })
    return features


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("Experiment 06: Control Text Top-K Scan (Baseline)")
    print("=" * 80)
    print(f"Model: {MODEL_ID}")
    print(f"Layers: {LAYERS}")
    print(f"Control texts: {len(CONTROL_TEXTS)}")

    # ------------------------------------------------------------------
    # Load cached results or run fresh API calls
    # ------------------------------------------------------------------
    if OUTPUT_PATH.exists():
        print(f"\nLoading cached results from {OUTPUT_PATH}")
        with open(OUTPUT_PATH) as fp:
            all_results = json.load(fp)
        # Re-parse features_flat if needed (in case of schema fixes)
        reparsed = 0
        for entry in all_results:
            if not entry.get("features_flat") and entry.get("response"):
                entry["features_flat"] = extract_features_from_response(entry["response"])
                reparsed += 1
        if reparsed:
            print(f"  Re-parsed features for {reparsed} entries")
            with open(OUTPUT_PATH, "w") as fp:
                json.dump(all_results, fp, indent=2, default=str)
            print(f"  Updated cache at {OUTPUT_PATH}")
        print(f"  Loaded {len(all_results)} entries")
    else:
        all_results = []
        total_calls = len(CONTROL_TEXTS) * len(LAYERS)
        call_num = 0
        print(f"Total API calls: {total_calls}\n")

        for text in CONTROL_TEXTS:
            short = text[:60] + ("..." if len(text) > 60 else "")
            print(f'--- Text: "{short}" ---')
            for layer in LAYERS:
                call_num += 1
                print(f"  [{call_num}/{total_calls}] Layer {layer:>2} ... ", end="", flush=True)
                resp = query_topk(text, layer)

                if "error" in resp:
                    print(f"ERROR: {resp['error']}")
                    features_flat = []
                else:
                    features_flat = extract_features_from_response(resp)
                    print(f"{len(features_flat)} feature activations")

                all_results.append({
                    "text": text,
                    "layer": layer,
                    "source": make_source(layer),
                    "response": resp,
                    "features_flat": features_flat,
                })

                # Polite delay (skip after last call)
                if call_num < total_calls:
                    time.sleep(DELAY_SECONDS)

        # Save raw results
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(OUTPUT_PATH, "w") as fp:
            json.dump(all_results, fp, indent=2, default=str)
        print(f"\nSaved results to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Summary: top features per layer
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SUMMARY: Top features per layer (across all control texts)")
    print("=" * 80)

    # Collect (layer, feature_index) -> max activation
    layer_features: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for entry in all_results:
        layer = entry["layer"]
        for f in entry["features_flat"]:
            fidx = f["feature_index"]
            act = f["activation"]
            if fidx is not None and act is not None:
                layer_features[layer][fidx] = max(layer_features[layer][fidx], act)

    for layer in sorted(layer_features.keys()):
        feats = layer_features[layer]
        sorted_feats = sorted(feats.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"\n  Layer {layer}:")
        for fidx, act in sorted_feats:
            print(f"    Feature {fidx:>6}  activation={act:.4f}")

    # Collect the full set of control feature indices per layer for comparison
    control_feature_set: dict[int, set[int]] = defaultdict(set)
    control_feature_act: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for entry in all_results:
        layer = entry["layer"]
        for f in entry["features_flat"]:
            fidx = f["feature_index"]
            act = f["activation"]
            if fidx is not None:
                control_feature_set[layer].add(fidx)
                control_feature_act[layer][fidx] = max(control_feature_act[layer][fidx], act or 0)

    # ------------------------------------------------------------------
    # Comparison with Bay Bridge scan (if available)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("COMPARISON: Bay Bridge features vs. Control features")
    print("=" * 80)

    if not BAY_BRIDGE_PATH.exists():
        print(f"\n  Bay Bridge scan not found at {BAY_BRIDGE_PATH}")
        print("  Skipping comparison. Run the Bay Bridge scan first, then re-run this script.")
        print("  (The control baseline data has been saved and can be compared later.)")
        return

    with open(BAY_BRIDGE_PATH) as fp:
        bb_data = json.load(fp)

    # Build Bay Bridge feature sets per layer
    bb_feature_act: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    bb_feature_token: dict[int, dict[int, str]] = defaultdict(dict)

    # The Bay Bridge data can be in several formats:
    #   1. {"metadata": ..., "parsed_records": [{"layer":0,"token":"The","feature_index":9149,"activation":47.25}, ...]}
    #   2. A list of {layer, response, features_flat} entries
    #   3. A list of flat records directly
    if isinstance(bb_data, dict) and "parsed_records" in bb_data:
        # Format 1: parsed_records from the Bay Bridge scan script
        records = bb_data["parsed_records"]
        print(f"  Loaded {len(records)} parsed records from Bay Bridge scan")
        for rec in records:
            layer = rec.get("layer")
            fidx = rec.get("feature_index")
            act = rec.get("activation", 0)
            token = rec.get("token", "")
            if layer is not None and fidx is not None:
                if isinstance(fidx, str) and fidx.isdigit():
                    fidx = int(fidx)
                if act and act > bb_feature_act[layer][fidx]:
                    bb_feature_act[layer][fidx] = act
                    bb_feature_token[layer][fidx] = token
    else:
        # Format 2/3: list-based formats
        if isinstance(bb_data, list):
            bb_entries = bb_data
        elif isinstance(bb_data, dict):
            bb_entries = bb_data.get("results", bb_data.get("scans", []))
            if not isinstance(bb_entries, list):
                bb_entries = [bb_data]
        else:
            bb_entries = []

        for entry in bb_entries:
            if not isinstance(entry, dict):
                continue
            layer = entry.get("layer")
            if layer is None:
                continue
            feats = entry.get("features_flat", [])
            if not feats:
                resp = entry.get("response", entry)
                feats = extract_features_from_response(resp)
            for f in feats:
                fidx = f.get("feature_index")
                act = f.get("activation", 0)
                token = f.get("token", "")
                if fidx is not None:
                    if act and act > bb_feature_act[layer][fidx]:
                        bb_feature_act[layer][fidx] = act
                        bb_feature_token[layer][fidx] = token

    if not bb_feature_act:
        print("\n  Could not parse Bay Bridge scan data. Skipping comparison.")
        return

    # Find discriminative features: in Bay Bridge but NOT in control, per layer
    print("\nDiscriminative features (in Bay Bridge, NOT in control):")
    print("-" * 80)

    all_discriminative = []
    for layer in sorted(set(list(bb_feature_act.keys()) + list(control_feature_act.keys()))):
        bb_feats = set(bb_feature_act[layer].keys())
        ctrl_feats = control_feature_set.get(layer, set())
        unique_to_bb = bb_feats - ctrl_feats

        for fidx in unique_to_bb:
            bb_act = bb_feature_act[layer][fidx]
            token = bb_feature_token[layer].get(fidx, "")
            all_discriminative.append({
                "layer": layer,
                "feature_index": fidx,
                "bb_activation": bb_act,
                "control_activation": 0.0,
                "activation_diff": bb_act,
                "token": token,
            })

    # Also include features present in both but with higher Bay Bridge activation
    print("\nFeatures in BOTH but with higher Bay Bridge activation:")
    print("-" * 80)

    all_shared_higher = []
    for layer in sorted(set(list(bb_feature_act.keys()) + list(control_feature_act.keys()))):
        bb_feats = set(bb_feature_act[layer].keys())
        ctrl_feats = control_feature_set.get(layer, set())
        shared = bb_feats & ctrl_feats

        for fidx in shared:
            bb_act = bb_feature_act[layer][fidx]
            ctrl_act = control_feature_act[layer].get(fidx, 0)
            diff = bb_act - ctrl_act
            if diff > 0:
                all_shared_higher.append({
                    "layer": layer,
                    "feature_index": fidx,
                    "bb_activation": bb_act,
                    "control_activation": ctrl_act,
                    "activation_diff": diff,
                    "token": bb_feature_token[layer].get(fidx, ""),
                })

    # Sort all discriminative features by activation difference (descending)
    all_discriminative.sort(key=lambda x: x["activation_diff"], reverse=True)
    all_shared_higher.sort(key=lambda x: x["activation_diff"], reverse=True)

    print(f"\n{'Layer':<8} {'Feature':<10} {'BB Act':>10} {'Ctrl Act':>10} {'Diff':>10} {'Token'}")
    print("-" * 70)
    for entry in all_discriminative[:30]:
        print(
            f"{entry['layer']:<8} {entry['feature_index']:<10} "
            f"{entry['bb_activation']:>10.4f} {entry['control_activation']:>10.4f} "
            f"{entry['activation_diff']:>10.4f} {entry['token']}"
        )

    print(f"\nTotal features unique to Bay Bridge: {len(all_discriminative)}")
    print(f"Total features in both (BB higher):  {len(all_shared_higher)}")

    if all_shared_higher:
        print(f"\nTop 20 shared features with largest Bay Bridge advantage:")
        print(f"{'Layer':<8} {'Feature':<10} {'BB Act':>10} {'Ctrl Act':>10} {'Diff':>10} {'Token'}")
        print("-" * 70)
        for entry in all_shared_higher[:20]:
            print(
                f"{entry['layer']:<8} {entry['feature_index']:<10} "
                f"{entry['bb_activation']:>10.4f} {entry['control_activation']:>10.4f} "
                f"{entry['activation_diff']:>10.4f} {entry['token']}"
            )

    # Save comparison results
    comparison_path = PROJECT_ROOT / "data" / "control_vs_baybridge_comparison.json"
    comparison = {
        "unique_to_bay_bridge": all_discriminative,
        "shared_bb_higher": all_shared_higher,
        "summary": {
            "total_unique_to_bb": len(all_discriminative),
            "total_shared_bb_higher": len(all_shared_higher),
            "layers_scanned": LAYERS,
            "control_texts": CONTROL_TEXTS,
        },
    }
    with open(comparison_path, "w") as fp:
        json.dump(comparison, fp, indent=2, default=str)
    print(f"\nComparison saved to {comparison_path}")


if __name__ == "__main__":
    main()
