"""
Experiment 07: Multi-Text Bay Bridge Activation Scan
=====================================================
Targeted activation scan at layers 20, 21, 22 using MULTIPLE Bay Bridge texts
to find SAE features that consistently activate across different mentions.

For each text x layer, we call Neuronpedia's search-topk-by-token endpoint,
then cross-reference which features fire on "Bay" and "Bridge" tokens
across all five texts.

Outputs:
    data/multi_text_bay_bridge_scan.json — full results with cross-text analysis
"""

import json
import os
import time
import traceback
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

MODEL_ID = "gemma-2-2b"
LAYERS = [20, 21, 22]
DELAY_SECONDS = 1.5
MAX_RETRIES = 3
RETRY_BACKOFF = 3.0  # seconds, multiplied by attempt number

TEXTS = [
    "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay.",
    "I drove across the Bay Bridge during rush hour traffic.",
    "The San Francisco-Oakland Bay Bridge was completed in 1936.",
    "After the 1989 earthquake, a section of the Bay Bridge collapsed.",
    "The new eastern span of the Bay Bridge opened in 2013.",
]

TOPK_URL = "https://www.neuronpedia.org/api/search-topk-by-token"
FEATURE_URL = "https://www.neuronpedia.org/api/feature/{model}/{source}/{index}"

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

OUTPUT_PATH = PROJECT_ROOT / "data" / "multi_text_bay_bridge_scan.json"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def api_call_with_retry(method, url, **kwargs):
    """Make an API call with retry logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if method == "POST":
                resp = requests.post(url, **kwargs)
            else:
                resp = requests.get(url, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            print(f"  [Attempt {attempt}/{MAX_RETRIES}] HTTP {status}: {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"  Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  FAILED after {MAX_RETRIES} attempts.")
                raise
        except requests.exceptions.RequestException as exc:
            print(f"  [Attempt {attempt}/{MAX_RETRIES}] Request error: {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"  Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def search_topk_by_token(text: str, layer: int) -> dict:
    """Call Neuronpedia search-topk-by-token for a given text and layer."""
    source = f"{layer}-gemmascope-res-16k"
    payload = {
        "modelId": MODEL_ID,
        "source": source,
        "text": text,
        "numResults": 20,
        "ignoreBos": True,
        "densityThreshold": 0.01,
    }
    return api_call_with_retry(
        "POST", TOPK_URL, headers=HEADERS, json=payload, timeout=60
    )


def get_feature_explanation(layer: int, index: int) -> dict:
    """Look up a feature's explanation on Neuronpedia."""
    source = f"{layer}-gemmascope-res-16k"
    url = f"https://www.neuronpedia.org/api/feature/{MODEL_ID}/{source}/{index}"
    return api_call_with_retry(
        "GET", url, headers={"X-Api-Key": API_KEY}, timeout=30
    )


def extract_token_features(response_data: dict) -> dict:
    """
    Parse the topk-by-token response.
    Returns: {token_str: [(feature_index, activation_value), ...], ...}
    """
    token_features = {}
    # The response is a list of token results; each token has top-k features
    results = response_data if isinstance(response_data, list) else response_data.get("results", [])

    for token_result in results:
        token_str = token_result.get("token", "")
        features = token_result.get("topFeatures", token_result.get("features", []))
        feat_list = []
        for f in features:
            feat_idx = f.get("feature_index", f.get("featureIndex", f.get("index")))
            act_val = f.get("activation_value", f.get("activationValue", f.get("value", 0)))
            if feat_idx is not None:
                feat_list.append((int(feat_idx), float(act_val)))
        token_features[token_str] = feat_list

    return token_features


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=" * 80)
    print("Experiment 07: Multi-Text Bay Bridge Activation Scan")
    print(f"Model: {MODEL_ID} | Layers: {LAYERS} | Texts: {len(TEXTS)}")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Phase 1: Collect activations for all text x layer combos
    # ------------------------------------------------------------------
    # Structure: {layer: {text_idx: {token: [(feat_idx, act_val), ...]}}}
    all_activations = {layer: {} for layer in LAYERS}
    raw_responses = []

    total_calls = len(TEXTS) * len(LAYERS)
    call_num = 0

    for layer in LAYERS:
        for text_idx, text in enumerate(TEXTS):
            call_num += 1
            short_text = text[:60] + "..." if len(text) > 60 else text
            print(f"\n[{call_num}/{total_calls}] Layer {layer} | Text {text_idx+1}: {short_text}")

            try:
                data = search_topk_by_token(text, layer)
                raw_responses.append({
                    "layer": layer,
                    "text_idx": text_idx,
                    "text": text,
                    "response": data,
                })
                token_features = extract_token_features(data)
                all_activations[layer][text_idx] = token_features

                # Print tokens found
                tokens_with_features = [t for t, fs in token_features.items() if fs]
                print(f"  Tokens with features: {tokens_with_features}")

            except Exception as exc:
                print(f"  ERROR: {exc}")
                traceback.print_exc()
                all_activations[layer][text_idx] = {}

            if call_num < total_calls:
                time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # Phase 2: Cross-text feature analysis
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Phase 2: Cross-Text Feature Analysis")
    print("=" * 80)

    # For each layer, find features on "Bay" and "Bridge" tokens
    # We need to match tokens containing "Bay" or "Bridge" (tokenizer may vary)
    bay_keywords = ["Bay", "bay", " Bay", "▁Bay"]
    bridge_keywords = ["Bridge", "bridge", " Bridge", "▁Bridge"]

    analysis = {}

    for layer in LAYERS:
        print(f"\n--- Layer {layer} ---")

        # Track: feature_index -> list of (text_idx, token, activation)
        bay_features = defaultdict(list)     # features on Bay tokens
        bridge_features = defaultdict(list)  # features on Bridge tokens
        all_features = defaultdict(list)     # all features across all tokens

        for text_idx in range(len(TEXTS)):
            token_features = all_activations[layer].get(text_idx, {})

            for token_str, feats in token_features.items():
                is_bay = any(kw in token_str for kw in bay_keywords)
                is_bridge = any(kw in token_str for kw in bridge_keywords)

                for feat_idx, act_val in feats:
                    record = {
                        "text_idx": text_idx,
                        "token": token_str,
                        "activation": act_val,
                    }
                    all_features[feat_idx].append(record)

                    if is_bay:
                        bay_features[feat_idx].append(record)
                    if is_bridge:
                        bridge_features[feat_idx].append(record)

        # (a) Features activating on "Bay" in multiple texts
        bay_multi = {
            idx: recs for idx, recs in bay_features.items()
            if len(set(r["text_idx"] for r in recs)) >= 2
        }
        print(f"  Features on 'Bay' in 2+ texts: {len(bay_multi)}")

        # (b) Features activating on "Bridge" in multiple texts
        bridge_multi = {
            idx: recs for idx, recs in bridge_features.items()
            if len(set(r["text_idx"] for r in recs)) >= 2
        }
        print(f"  Features on 'Bridge' in 2+ texts: {len(bridge_multi)}")

        # (c) Features on BOTH Bay and Bridge tokens (composite candidates)
        composite = set(bay_features.keys()) & set(bridge_features.keys())
        composite_multi = {
            idx for idx in composite
            if (len(set(r["text_idx"] for r in bay_features[idx])) >= 2
                or len(set(r["text_idx"] for r in bridge_features[idx])) >= 2)
        }
        print(f"  Features on BOTH Bay+Bridge: {len(composite)} (multi-text: {len(composite_multi)})")

        # (d) Features appearing in 3+ texts (on any token)
        consistent = {
            idx: recs for idx, recs in all_features.items()
            if len(set(r["text_idx"] for r in recs)) >= 3
        }
        # Also filter to those on Bay or Bridge tokens
        consistent_bay_bridge = {
            idx: recs for idx, recs in consistent.items()
            if idx in bay_features or idx in bridge_features
        }
        print(f"  Features in 3+ texts (any token): {len(consistent)}")
        print(f"  Features in 3+ texts & on Bay/Bridge: {len(consistent_bay_bridge)}")

        analysis[layer] = {
            "bay_multi": {
                str(idx): [
                    {"text_idx": r["text_idx"], "token": r["token"], "activation": r["activation"]}
                    for r in recs
                ]
                for idx, recs in bay_multi.items()
            },
            "bridge_multi": {
                str(idx): [
                    {"text_idx": r["text_idx"], "token": r["token"], "activation": r["activation"]}
                    for r in recs
                ]
                for idx, recs in bridge_multi.items()
            },
            "composite_features": sorted(composite),
            "composite_multi_text": sorted(composite_multi),
            "consistent_3plus": {
                str(idx): len(set(r["text_idx"] for r in recs))
                for idx, recs in consistent_bay_bridge.items()
            },
            "all_bay_features": sorted(bay_features.keys()),
            "all_bridge_features": sorted(bridge_features.keys()),
        }

    # ------------------------------------------------------------------
    # Phase 3: Look up explanations for the most promising candidates
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Phase 3: Feature Explanation Lookups")
    print("=" * 80)

    # Collect the most promising feature indices per layer
    # Priority: composite multi-text > bay_multi + bridge_multi > consistent_bay_bridge
    candidates_to_lookup = []

    for layer in LAYERS:
        a = analysis[layer]

        # All composite multi-text features
        for idx in a["composite_multi_text"]:
            candidates_to_lookup.append((layer, idx))

        # Top bay-multi features (by number of texts)
        bay_by_text_count = sorted(
            a["bay_multi"].items(),
            key=lambda x: len(set(r["text_idx"] for r in x[1])),
            reverse=True,
        )
        for idx_str, _ in bay_by_text_count[:5]:
            candidates_to_lookup.append((layer, int(idx_str)))

        # Top bridge-multi features
        bridge_by_text_count = sorted(
            a["bridge_multi"].items(),
            key=lambda x: len(set(r["text_idx"] for r in x[1])),
            reverse=True,
        )
        for idx_str, _ in bridge_by_text_count[:5]:
            candidates_to_lookup.append((layer, int(idx_str)))

        # Consistent 3+ text features on Bay/Bridge
        for idx_str in list(a["consistent_3plus"].keys())[:5]:
            candidates_to_lookup.append((layer, int(idx_str)))

    # De-duplicate
    seen = set()
    unique_candidates = []
    for layer, idx in candidates_to_lookup:
        key = (layer, idx)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(key)

    print(f"\nLooking up {len(unique_candidates)} candidate features...")
    explanations = {}

    for i, (layer, idx) in enumerate(unique_candidates):
        print(f"  [{i+1}/{len(unique_candidates)}] Layer {layer}, Feature {idx} ... ", end="", flush=True)
        try:
            feat_data = get_feature_explanation(layer, idx)
            explanation = feat_data.get("explanations", [{}])
            if explanation:
                desc = explanation[0].get("description", "(no description)")
            else:
                desc = feat_data.get("explanation", "(no explanation found)")
            explanations[f"{layer}:{idx}"] = {
                "layer": layer,
                "index": idx,
                "explanation": desc,
                "neuronpedia_url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{idx}",
            }
            print(f"=> {desc[:80]}")
        except Exception as exc:
            print(f"ERROR: {exc}")
            explanations[f"{layer}:{idx}"] = {
                "layer": layer,
                "index": idx,
                "explanation": f"(lookup failed: {exc})",
                "neuronpedia_url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{idx}",
            }

        if i < len(unique_candidates) - 1:
            time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # Phase 4: Check overlap with known GGB feature (21:4183)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Phase 4: Overlap with Golden Gate Bridge Feature (21:4183)")
    print("=" * 80)

    ggb_feature = 4183
    ggb_layer = 21
    ggb_overlap = False

    a21 = analysis.get(21, {})
    if ggb_feature in [int(x) for x in a21.get("bay_multi", {}).keys()]:
        print(f"  Feature 21:4183 activates on 'Bay' tokens across texts!")
        ggb_overlap = True
    if ggb_feature in [int(x) for x in a21.get("bridge_multi", {}).keys()]:
        print(f"  Feature 21:4183 activates on 'Bridge' tokens across texts!")
        ggb_overlap = True
    if ggb_feature in a21.get("composite_features", []):
        print(f"  Feature 21:4183 is a composite (Bay + Bridge) feature!")
        ggb_overlap = True
    if str(ggb_feature) in a21.get("consistent_3plus", {}):
        print(f"  Feature 21:4183 appears in {a21['consistent_3plus'][str(ggb_feature)]}+ texts!")
        ggb_overlap = True

    # Also check all layers
    for layer in LAYERS:
        a = analysis[layer]
        all_bay = a.get("all_bay_features", [])
        all_bridge = a.get("all_bridge_features", [])
        if layer == ggb_layer:
            if ggb_feature in all_bay:
                print(f"  Layer {layer}: 4183 found in Bay features")
            if ggb_feature in all_bridge:
                print(f"  Layer {layer}: 4183 found in Bridge features")

    if not ggb_overlap:
        print("  Feature 21:4183 (GGB) does NOT appear in Bay Bridge activations.")
        print("  This suggests Bay Bridge and Golden Gate Bridge may use different features.")

    # Look up GGB feature if not already in our set
    if "21:4183" not in explanations:
        print("\n  Looking up GGB feature 21:4183 for comparison...")
        time.sleep(DELAY_SECONDS)
        try:
            ggb_data = get_feature_explanation(21, 4183)
            ggb_expl = ggb_data.get("explanations", [{}])
            if ggb_expl:
                ggb_desc = ggb_expl[0].get("description", "(no description)")
            else:
                ggb_desc = ggb_data.get("explanation", "(no explanation)")
            explanations["21:4183"] = {
                "layer": 21,
                "index": 4183,
                "explanation": ggb_desc,
                "neuronpedia_url": "https://www.neuronpedia.org/gemma-2-2b/21-gemmascope-res-16k/4183",
                "is_ggb_reference": True,
            }
            print(f"  GGB feature explanation: {ggb_desc[:80]}")
        except Exception as exc:
            print(f"  Failed to look up GGB feature: {exc}")

    # ------------------------------------------------------------------
    # Phase 5: Save results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "model": MODEL_ID,
            "layers": LAYERS,
            "texts": TEXTS,
            "num_results_per_call": 20,
            "density_threshold": 0.01,
        },
        "analysis_by_layer": {},
        "explanations": explanations,
        "ggb_overlap": ggb_overlap,
    }

    for layer in LAYERS:
        output["analysis_by_layer"][str(layer)] = analysis[layer]

    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Phase 6: Detailed Report
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("DETAILED REPORT: Multi-Text Bay Bridge Feature Scan")
    print("=" * 80)

    print("\n" + "-" * 80)
    print("1. CANDIDATE BAY BRIDGE FEATURES WITH EXPLANATIONS")
    print("-" * 80)

    for key, info in sorted(explanations.items(), key=lambda x: (x[1]["layer"], x[1]["index"])):
        layer = info["layer"]
        idx = info["index"]
        expl = info["explanation"]
        url = info["neuronpedia_url"]

        # Determine category
        a = analysis.get(layer, {})
        categories = []
        if str(idx) in a.get("bay_multi", {}):
            n_texts = len(set(r["text_idx"] for r in a["bay_multi"][str(idx)]))
            categories.append(f"Bay-multi({n_texts}texts)")
        if str(idx) in a.get("bridge_multi", {}):
            n_texts = len(set(r["text_idx"] for r in a["bridge_multi"][str(idx)]))
            categories.append(f"Bridge-multi({n_texts}texts)")
        if idx in a.get("composite_features", []):
            categories.append("COMPOSITE(Bay+Bridge)")
        if idx in a.get("composite_multi_text", []):
            categories.append("COMPOSITE-MULTI")
        if str(idx) in a.get("consistent_3plus", {}):
            categories.append(f"Consistent({a['consistent_3plus'][str(idx)]}texts)")
        if info.get("is_ggb_reference"):
            categories.append("GGB-REFERENCE")

        cat_str = " | ".join(categories) if categories else "single-text"
        print(f"\n  Feature {layer}:{idx}")
        print(f"    Explanation: {expl}")
        print(f"    Categories:  {cat_str}")
        print(f"    URL: {url}")

    print("\n" + "-" * 80)
    print("2. OVERLAP WITH GOLDEN GATE BRIDGE (GGB) FEATURE")
    print("-" * 80)

    if ggb_overlap:
        print("  The known GGB feature (21:4183) DOES activate on Bay Bridge text.")
        print("  This suggests a shared 'bridge' or 'SF landmark' representation.")
    else:
        print("  The known GGB feature (21:4183) does NOT activate on Bay Bridge text.")
        print("  This suggests Bay Bridge has distinct representations from GGB.")

    if "21:4183" in explanations:
        print(f"  GGB explanation: {explanations['21:4183']['explanation']}")

    print("\n" + "-" * 80)
    print("3. UNIFIED 'BAY BRIDGE' FEATURE vs DECOMPOSITION")
    print("-" * 80)

    # Check if any composite features exist across multiple texts
    has_unified = False
    for layer in LAYERS:
        a = analysis[layer]
        if a["composite_multi_text"]:
            has_unified = True
            print(f"  Layer {layer}: COMPOSITE features on both Bay+Bridge in multiple texts:")
            for idx in a["composite_multi_text"]:
                key = f"{layer}:{idx}"
                expl = explanations.get(key, {}).get("explanation", "?")
                print(f"    Feature {idx}: {expl[:70]}")

    if not has_unified:
        print("  NO composite features found that fire on both 'Bay' and 'Bridge'")
        print("  across multiple texts. This suggests DECOMPOSITION into separate")
        print("  lexical/semantic components rather than a unified 'Bay Bridge' feature.")

    # Show what Bay-specific and Bridge-specific features look like
    for layer in LAYERS:
        a = analysis[layer]
        if a["bay_multi"]:
            top_bay = sorted(
                a["bay_multi"].items(),
                key=lambda x: len(set(r["text_idx"] for r in x[1])),
                reverse=True,
            )[:3]
            print(f"\n  Layer {layer} top Bay-specific features:")
            for idx_str, recs in top_bay:
                n = len(set(r["text_idx"] for r in recs))
                key = f"{layer}:{int(idx_str)}"
                expl = explanations.get(key, {}).get("explanation", "?")
                avg_act = sum(r["activation"] for r in recs) / len(recs)
                print(f"    Feature {idx_str} ({n} texts, avg act={avg_act:.2f}): {expl[:60]}")

        if a["bridge_multi"]:
            top_bridge = sorted(
                a["bridge_multi"].items(),
                key=lambda x: len(set(r["text_idx"] for r in x[1])),
                reverse=True,
            )[:3]
            print(f"  Layer {layer} top Bridge-specific features:")
            for idx_str, recs in top_bridge:
                n = len(set(r["text_idx"] for r in recs))
                key = f"{layer}:{int(idx_str)}"
                expl = explanations.get(key, {}).get("explanation", "?")
                avg_act = sum(r["activation"] for r in recs) / len(recs)
                print(f"    Feature {idx_str} ({n} texts, avg act={avg_act:.2f}): {expl[:60]}")

    print("\n" + "-" * 80)
    print("4. RECOMMENDED FEATURES FOR STEERING EXPERIMENTS")
    print("-" * 80)

    # Rank all candidates by: composite-multi > bay-multi(most texts) > bridge-multi > consistent
    recommendations = []

    for layer in LAYERS:
        a = analysis[layer]

        # Composite multi-text (highest priority)
        for idx in a["composite_multi_text"]:
            key = f"{layer}:{idx}"
            expl = explanations.get(key, {}).get("explanation", "?")
            bay_texts = len(set(r["text_idx"] for r in a["bay_multi"].get(str(idx), [])))
            bridge_texts = len(set(r["text_idx"] for r in a["bridge_multi"].get(str(idx), [])))
            score = bay_texts + bridge_texts + 5  # bonus for composite
            recommendations.append({
                "layer": layer,
                "index": idx,
                "explanation": expl,
                "score": score,
                "reason": f"COMPOSITE: Bay({bay_texts}t) + Bridge({bridge_texts}t)",
                "url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{idx}",
            })

        # Bay multi (medium priority)
        for idx_str, recs in a["bay_multi"].items():
            idx = int(idx_str)
            if idx not in a["composite_multi_text"]:
                n = len(set(r["text_idx"] for r in recs))
                if n >= 3:
                    key = f"{layer}:{idx}"
                    expl = explanations.get(key, {}).get("explanation", "?")
                    recommendations.append({
                        "layer": layer,
                        "index": idx,
                        "explanation": expl,
                        "score": n + 2,
                        "reason": f"Bay-consistent: {n} texts",
                        "url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{idx}",
                    })

        # Bridge multi
        for idx_str, recs in a["bridge_multi"].items():
            idx = int(idx_str)
            if idx not in a["composite_multi_text"]:
                n = len(set(r["text_idx"] for r in recs))
                if n >= 3:
                    key = f"{layer}:{idx}"
                    expl = explanations.get(key, {}).get("explanation", "?")
                    # Check if already added as bay
                    already = any(r["layer"] == layer and r["index"] == idx for r in recommendations)
                    if not already:
                        recommendations.append({
                            "layer": layer,
                            "index": idx,
                            "explanation": expl,
                            "score": n + 1,
                            "reason": f"Bridge-consistent: {n} texts",
                            "url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{idx}",
                        })

    recommendations.sort(key=lambda x: x["score"], reverse=True)

    if recommendations:
        print("\n  Ranked candidates for steering (highest priority first):\n")
        for i, rec in enumerate(recommendations[:15], 1):
            print(f"  {i:2d}. Feature {rec['layer']}:{rec['index']}  [score={rec['score']}]")
            print(f"      Explanation: {rec['explanation'][:70]}")
            print(f"      Reason: {rec['reason']}")
            print(f"      URL: {rec['url']}")
            print()
    else:
        print("  No strong candidates found. Consider:")
        print("  - Expanding to 131K dictionaries for finer granularity")
        print("  - Scanning additional layers (e.g., 15-25)")
        print("  - Using the GGB feature (21:4183) as a steering baseline")

    # Save recommendations to output
    output["recommendations"] = recommendations
    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)

    print("\n" + "=" * 80)
    print(f"All results saved to {OUTPUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
