"""
Experiment 03: Golden Gate Bridge Top-K Activation Scan (All Layers)
====================================================================
For each of the 26 layers (0-25) in Gemma 2 2B, use Neuronpedia's
search-topk-by-token API to find which SAE features activate most
strongly on Golden Gate Bridge text. This establishes the comparison
baseline for the Bay Bridge analysis.

Outputs:
    data/ggb_topk_all_layers.json — full results for all 26 layers
"""

import json
import os
import time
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
TEXT = "The Golden Gate Bridge is an iconic suspension bridge in San Francisco."
NUM_RESULTS = 20
NUM_LAYERS = 26
DELAY_SECONDS = 1.0
MAX_RETRIES = 3
RETRY_BACKOFF = 5.0  # seconds to wait before retry (multiplied by attempt)

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

OUTPUT_PATH = PROJECT_ROOT / "data" / "ggb_topk_all_layers.json"

# Tokens of special interest
HIGHLIGHT_TOKENS = {"Golden", "Gate", "Bridge", "golden", "gate", "bridge"}
# Known GGB feature to check
KNOWN_GGB_FEATURE = {"layer": 21, "index": 4183}


# ---------------------------------------------------------------------------
# API call with retries
# ---------------------------------------------------------------------------

def query_layer(layer: int) -> dict:
    """Query Neuronpedia search-topk-by-token for one layer. Returns raw JSON."""
    source = f"{layer}-gemmascope-res-16k"
    payload = {
        "modelId": MODEL_ID,
        "source": source,
        "text": TEXT,
        "numResults": NUM_RESULTS,
        "ignoreBos": True,
        "densityThreshold": 0.01,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                API_URL, headers=HEADERS, json=payload, timeout=60
            )
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            print(f"  [attempt {attempt}/{MAX_RETRIES}] HTTP {status}: {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"  Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise
        except requests.RequestException as exc:
            print(f"  [attempt {attempt}/{MAX_RETRIES}] Request error: {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"  Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_layer_results(raw: dict, layer: int) -> dict:
    """
    Parse the topk-by-token response into a structured dict.

    The API returns a list of token results, each containing:
      - token (str)
      - token_index (int)
      - top features with their activations
    """
    token_results = []

    # The response structure may vary; handle both list and dict forms
    results_list = raw if isinstance(raw, list) else raw.get("results", [])

    for token_entry in results_list:
        token_str = token_entry.get("token", "")
        token_index = token_entry.get("position", token_entry.get("token_index", None))

        features = []
        top_features = token_entry.get("topFeatures", token_entry.get("top_features", []))
        for feat in top_features:
            features.append({
                "feature_index": feat.get("feature_index", feat.get("featureIndex", feat.get("index"))),
                "activation": feat.get("activation_value", feat.get("activationValue", feat.get("activation"))),
            })

        token_results.append({
            "token": token_str,
            "position": token_index,
            "features": features,
        })

    return {
        "layer": layer,
        "source": f"{layer}-gemmascope-res-16k",
        "token_results": token_results,
    }


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def get_top_features_for_layer(parsed: dict, n: int = 5) -> list[dict]:
    """Return the top N features by activation value across all tokens in a layer."""
    all_features = []
    for tr in parsed["token_results"]:
        for feat in tr["features"]:
            act = feat.get("activation")
            if act is not None:
                all_features.append({
                    "feature_index": feat["feature_index"],
                    "activation": act,
                    "token": tr["token"],
                    "position": tr["position"],
                })
    all_features.sort(key=lambda f: f["activation"], reverse=True)
    return all_features[:n]


def find_highlight_features(parsed: dict) -> list[dict]:
    """Find features that activate on tokens of interest (Golden, Gate, Bridge)."""
    matches = []
    for tr in parsed["token_results"]:
        # Check if this token matches any highlight token (strip whitespace)
        token_clean = tr["token"].strip()
        if token_clean in HIGHLIGHT_TOKENS:
            for feat in tr["features"]:
                act = feat.get("activation")
                if act is not None:
                    matches.append({
                        "feature_index": feat["feature_index"],
                        "activation": act,
                        "token": tr["token"],
                        "position": tr["position"],
                    })
    matches.sort(key=lambda f: f["activation"], reverse=True)
    return matches


def check_known_feature(parsed: dict) -> dict | None:
    """Check if the known GGB feature (layer 21, index 4183) appears."""
    if parsed["layer"] != KNOWN_GGB_FEATURE["layer"]:
        return None
    for tr in parsed["token_results"]:
        for feat in tr["features"]:
            if feat["feature_index"] == KNOWN_GGB_FEATURE["index"]:
                return {
                    "feature_index": feat["feature_index"],
                    "activation": feat.get("activation"),
                    "token": tr["token"],
                    "position": tr["position"],
                }
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_layer_results = []
    feature_4183_report = None

    print(f"Scanning {NUM_LAYERS} layers of {MODEL_ID} with text:")
    print(f'  "{TEXT}"')
    print(f"  numResults={NUM_RESULTS}, densityThreshold=0.01")
    print(f"  Output: {OUTPUT_PATH}")
    print("=" * 90)

    for layer in range(NUM_LAYERS):
        source = f"{layer}-gemmascope-res-16k"
        print(f"\n[Layer {layer:2d}/25] {source} ... ", end="", flush=True)

        try:
            raw = query_layer(layer)
            parsed = parse_layer_results(raw, layer)
            all_layer_results.append({
                "layer": layer,
                "source": source,
                "raw": raw,
                "parsed": parsed,
            })
            n_tokens = len(parsed["token_results"])
            total_feats = sum(len(tr["features"]) for tr in parsed["token_results"])
            print(f"OK ({n_tokens} tokens, {total_feats} feature activations)")

            # --- Per-layer summary ---
            top5 = get_top_features_for_layer(parsed, n=5)
            if top5:
                print(f"  Top 5 features by activation:")
                for rank, f in enumerate(top5, 1):
                    print(
                        f"    {rank}. Feature {f['feature_index']:>6d}  "
                        f"act={f['activation']:.4f}  "
                        f"token={f['token']!r}"
                    )

            # --- Highlight tokens ---
            highlights = find_highlight_features(parsed)
            if highlights:
                # De-dup by feature index for summary, keep top activation
                seen_feats = {}
                for h in highlights:
                    fi = h["feature_index"]
                    if fi not in seen_feats or h["activation"] > seen_feats[fi]["activation"]:
                        seen_feats[fi] = h
                highlight_list = sorted(seen_feats.values(), key=lambda x: x["activation"], reverse=True)
                print(f"  Features on Golden/Gate/Bridge tokens ({len(highlight_list)} unique):")
                for h in highlight_list[:10]:
                    print(
                        f"    Feature {h['feature_index']:>6d}  "
                        f"act={h['activation']:.4f}  "
                        f"token={h['token']!r}"
                    )

            # --- Check known GGB feature ---
            known = check_known_feature(parsed)
            if known:
                feature_4183_report = known
                print(f"  *** FOUND feature 4183 at layer 21! ***")
                print(
                    f"      activation={known['activation']:.4f}  "
                    f"token={known['token']!r}  "
                    f"position={known['position']}"
                )

        except Exception as exc:
            print(f"FAILED: {exc}")
            all_layer_results.append({
                "layer": layer,
                "source": source,
                "error": str(exc),
            })

        # Polite delay
        if layer < NUM_LAYERS - 1:
            time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # Save full results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Save only the parsed data (not raw) for the JSON dump — raw is kept
    # for completeness but we'll save everything.
    save_data = {
        "metadata": {
            "model": MODEL_ID,
            "text": TEXT,
            "num_results_per_token": NUM_RESULTS,
            "density_threshold": 0.01,
            "num_layers": NUM_LAYERS,
        },
        "layers": [],
    }
    for lr in all_layer_results:
        entry = {
            "layer": lr["layer"],
            "source": lr["source"],
        }
        if "error" in lr:
            entry["error"] = lr["error"]
        else:
            entry["raw"] = lr["raw"]
            entry["parsed"] = lr["parsed"]
        save_data["layers"].append(entry)

    with open(OUTPUT_PATH, "w") as fp:
        json.dump(save_data, fp, indent=2, default=str)
    print(f"\nSaved full results to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("FINAL SUMMARY")
    print("=" * 90)

    # Report on feature 4183 at layer 21
    print(f"\n--- Feature 4183 @ Layer 21 ---")
    if feature_4183_report:
        print(
            f"  FOUND: activation={feature_4183_report['activation']:.4f}  "
            f"token={feature_4183_report['token']!r}  "
            f"position={feature_4183_report['position']}"
        )
    else:
        print("  NOT FOUND in top-20 results for any token at layer 21.")
        # Check if layer 21 had an error
        layer21 = next((lr for lr in all_layer_results if lr["layer"] == 21), None)
        if layer21 and "error" in layer21:
            print(f"  (Layer 21 had an error: {layer21['error']})")

    # Cross-layer summary of GGB-related features
    print(f"\n--- Top GGB-related features across all layers ---")
    all_ggb_features = []
    for lr in all_layer_results:
        if "parsed" not in lr:
            continue
        parsed = lr["parsed"]
        highlights = find_highlight_features(parsed)
        for h in highlights:
            h["layer"] = parsed["layer"]
        all_ggb_features.extend(highlights)

    all_ggb_features.sort(key=lambda f: f["activation"], reverse=True)
    if all_ggb_features:
        print(f"  {len(all_ggb_features)} total feature activations on Golden/Gate/Bridge tokens")
        print(f"  Top 20 by activation:")
        for rank, f in enumerate(all_ggb_features[:20], 1):
            print(
                f"    {rank:2d}. Layer {f['layer']:2d}  "
                f"Feature {f['feature_index']:>6d}  "
                f"act={f['activation']:.4f}  "
                f"token={f['token']!r}"
            )
    else:
        print("  No features found activating on Golden/Gate/Bridge tokens.")

    print(f"\nDone. Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
