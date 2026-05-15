"""
Novel Experiment 12: SF/Bridge Feature Search in Gemma 2 9B
============================================================
Search for SF/bridge features in Gemma 2 9B via the Neuronpedia API to
determine whether the same monosemantic features exist at larger scale.

Uses the Neuronpedia API exclusively -- no local model loading, no torch,
no transformers.

Approach:
  1. Explanation search with the same queries used in experiments 01/07:
     "Bay Bridge", "Golden Gate Bridge", "San Francisco", etc.
  2. TopK-by-token inference on Bay Bridge text across available layers.
  3. Gracefully handle the case where 9B is not supported by Neuronpedia.

The model ID for 9B on Neuronpedia is "gemma-2-9b" and source sets follow
the "gemmascope-res-16k" pattern.

Outputs:
    data/9b_feature_search.json
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import load_api_key, save_experiment_results
from src.neuronpedia_client import NeuronpediaClient, NeuronpediaError
from src.keyword_utils import count_fixation_keywords, FIXATION_KEYWORDS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "9b_feature_search.json"

# Model identifiers for Gemma 2 9B
MODEL_ID_9B = "gemma-2-9b"
SOURCE_SET_9B = "gemmascope-res-16k"

# Gemma 2 9B has 42 layers (per the published architecture)
NUM_LAYERS_9B = 42

# Layers to scan for topk search (sample evenly across depth)
# Early, mid-early, middle, mid-late, late
LAYERS_TO_SCAN = [5, 10, 15, 20, 25, 30, 35, 40]

# Explanation search queries (same as experiment 01)
EXPLANATION_QUERIES = [
    "Bay Bridge",
    "Golden Gate Bridge",
    "San Francisco",
    "Oakland",
    "bridge",
    "Bay Area",
    "San Francisco Bay",
    "SF landmarks",
]

# Texts for topk-by-token inference
TOPK_TEXTS = [
    "The Bay Bridge connects San Francisco and Oakland across the Bay.",
    "The Golden Gate Bridge is an iconic landmark in San Francisco.",
    "San Francisco is a beautiful city known for its bridges and bay.",
]

# Tokens that should activate a bridge/SF feature
SF_BRIDGE_TOKENS = {
    "golden", "gate", "bridge", "san", "francisco",
    "bay", "oakland", "landmark", "iconic",
}

DELAY_SECONDS = 2.0


# ---------------------------------------------------------------------------
# Phase 1: Test model availability
# ---------------------------------------------------------------------------

def test_model_availability(client: NeuronpediaClient) -> bool:
    """Test whether Gemma 2 9B is available on Neuronpedia by trying
    a lightweight feature lookup.

    Returns True if the model is accessible, False otherwise.
    """
    print("  Testing Gemma 2 9B availability on Neuronpedia ...")
    try:
        # Try to get a known feature (layer 0, index 0)
        resp = client.get_feature(
            "0-gemmascope-res-16k",
            0,
            model_id=MODEL_ID_9B,
        )
        # If we get a response, the model exists
        if resp and isinstance(resp, dict):
            print("  Gemma 2 9B is AVAILABLE on Neuronpedia.")
            return True
        else:
            print("  Gemma 2 9B returned empty response -- may not be supported.")
            return False
    except NeuronpediaError as exc:
        error_str = str(exc)
        if "404" in error_str or "not found" in error_str.lower():
            print(f"  Gemma 2 9B is NOT AVAILABLE on Neuronpedia (404).")
            return False
        elif "401" in error_str or "403" in error_str:
            print(f"  Auth error when checking 9B -- continuing anyway: {exc}")
            return True  # May still work for some endpoints
        else:
            print(f"  Error checking 9B availability: {exc}")
            print("  Will attempt searches anyway ...")
            return True  # Optimistically try


# ---------------------------------------------------------------------------
# Phase 2: Explanation search
# ---------------------------------------------------------------------------

def run_explanation_search(client: NeuronpediaClient) -> list[dict]:
    """Search for SF/bridge features via explanation search."""
    all_results = []
    seen_keys = set()

    for i, query in enumerate(EXPLANATION_QUERIES):
        print(f"\n  [{i+1}/{len(EXPLANATION_QUERIES)}] Searching: {query!r} ...",
              end=" ", flush=True)
        try:
            resp = client.search_explanation(query)
            time.sleep(DELAY_SECONDS)
        except NeuronpediaError as exc:
            print(f"FAILED: {exc}")
            time.sleep(DELAY_SECONDS)
            continue

        # Parse results
        results = resp if isinstance(resp, list) else resp.get(
            "results", resp.get("explanations", [])
        )
        print(f"{len(results)} results total")

        # Filter to gemma-2-9b model
        model_hits = 0
        for item in results:
            model = item.get("modelId", "")
            if model != MODEL_ID_9B:
                continue

            layer_source = item.get("layer", "")
            index_raw = item.get("index", "")
            description = item.get("description", "").strip()

            try:
                index_int = int(index_raw)
            except (ValueError, TypeError):
                continue

            key = (layer_source, index_int)
            if key not in seen_keys:
                seen_keys.add(key)
                all_results.append({
                    "method": "explanation_search",
                    "query": query,
                    "layer": layer_source,
                    "index": index_int,
                    "description": description,
                    "cosine_similarity": item.get("cosine_similarity"),
                })
                model_hits += 1

        print(f"    {model_hits} new features for {MODEL_ID_9B}")

    return all_results


# ---------------------------------------------------------------------------
# Phase 3: TopK-by-token search
# ---------------------------------------------------------------------------

def run_topk_search(client: NeuronpediaClient) -> list[dict]:
    """Search for SF/bridge features via topk-by-token across sampled layers."""
    all_results = []
    feature_scores = defaultdict(
        lambda: {"total_act": 0.0, "hit_tokens": [], "positions": [],
                 "layers": set()}
    )

    total_calls = len(LAYERS_TO_SCAN) * len(TOPK_TEXTS)
    call_idx = 0

    for layer in LAYERS_TO_SCAN:
        source = f"{layer}-gemmascope-res-16k"

        for text in TOPK_TEXTS:
            call_idx += 1
            text_preview = text[:50]
            print(f"\n  [{call_idx}/{total_calls}] layer={layer}  "
                  f"text={text_preview!r} ...", end=" ", flush=True)

            try:
                resp = client.search_topk_by_token(
                    text=text,
                    source=source,
                    model_id=MODEL_ID_9B,
                    num_results=10,
                )
                time.sleep(DELAY_SECONDS)
            except NeuronpediaError as exc:
                error_str = str(exc)
                if "404" in error_str or "not found" in error_str.lower():
                    print(f"NOT SUPPORTED (layer {layer})")
                    time.sleep(DELAY_SECONDS)
                    continue
                elif "500" in error_str or "server" in error_str.lower():
                    print(f"SERVER ERROR")
                    time.sleep(DELAY_SECONDS)
                    continue
                else:
                    print(f"ERROR: {exc}")
                    time.sleep(DELAY_SECONDS)
                    continue

            # Parse token-level results
            results = resp.get("results", [])
            print(f"{len(results)} tokens")

            for item in results:
                token = item.get("token", "").strip().lower()
                position = item.get("position", -1)
                is_sf_token = any(t in token for t in SF_BRIDGE_TOKENS)

                for feat in item.get("topFeatures", []):
                    feat_idx = feat.get("featureIndex", feat.get("index"))
                    act_val = feat.get("activationValue", 0)

                    if is_sf_token and feat_idx is not None:
                        key = (source, feat_idx)
                        feature_scores[key]["total_act"] += act_val
                        feature_scores[key]["hit_tokens"].append(token)
                        feature_scores[key]["positions"].append(position)
                        feature_scores[key]["layers"].add(layer)

    # Convert to list and sort
    for (source, feat_idx), info in sorted(
        feature_scores.items(),
        key=lambda x: x[1]["total_act"],
        reverse=True,
    ):
        all_results.append({
            "method": "topk_by_token",
            "layer": source,
            "index": feat_idx,
            "total_activation": round(info["total_act"], 2),
            "hit_tokens": list(set(info["hit_tokens"])),
            "num_hits": len(info["hit_tokens"]),
            "layers_found_in": sorted(info["layers"]),
        })

    return all_results


# ---------------------------------------------------------------------------
# Analysis & printing
# ---------------------------------------------------------------------------

def analyze_and_print(
    explanation_results: list[dict],
    topk_results: list[dict],
) -> dict:
    """Combine results, rank features, and print summary."""

    print("\n" + "=" * 100)
    print(f"FEATURE SEARCH RESULTS FOR {MODEL_ID_9B}")
    print("=" * 100)

    # --- Explanation search results ---
    print(f"\n  Explanation search: {len(explanation_results)} unique features found")
    if explanation_results:
        print(f"\n  {'Layer':<35} {'Index':>7}  {'Description':<50} {'Query'}")
        print(f"  {'-' * 100}")
        for feat in explanation_results[:30]:
            print(f"  {feat['layer']:<35} {feat['index']:>7}  "
                  f"{feat['description'][:48]:<50} {feat['query']}")

    # --- TopK search results ---
    print(f"\n  TopK-by-token search: {len(topk_results)} features activating "
          f"on SF/bridge tokens")
    if topk_results:
        print(f"\n  {'Layer':<35} {'Index':>7}  {'Total Act':>10}  "
              f"{'Hits':>5}  {'Hit Tokens'}")
        print(f"  {'-' * 100}")
        for feat in topk_results[:20]:
            tokens_str = ", ".join(feat['hit_tokens'][:5])
            if len(feat['hit_tokens']) > 5:
                tokens_str += f" (+{len(feat['hit_tokens'])-5} more)"
            print(f"  {feat['layer']:<35} {feat['index']:>7}  "
                  f"{feat['total_activation']:>10.2f}  "
                  f"{feat['num_hits']:>5}  {tokens_str}")

    # --- Cross-reference: features found by both methods ---
    expl_keys = {
        (f["layer"], f["index"]) for f in explanation_results
    }
    topk_keys = {
        (f["layer"], f["index"]) for f in topk_results
    }
    overlap = expl_keys & topk_keys

    print(f"\n  Features found by BOTH methods: {len(overlap)}")
    if overlap:
        for layer, idx in sorted(overlap):
            # Find details from both
            expl_desc = ""
            for f in explanation_results:
                if f["layer"] == layer and f["index"] == idx:
                    expl_desc = f["description"][:60]
                    break
            topk_act = 0
            for f in topk_results:
                if f["layer"] == layer and f["index"] == idx:
                    topk_act = f["total_activation"]
                    break
            print(f"    {layer}:{idx}  act={topk_act:.2f}  desc={expl_desc!r}")

    # --- Comparison with Gemma 2 2B feature 4183 ---
    print(f"\n  NOTE: In Gemma 2 2B, the primary SF/landmarks feature is")
    print(f"    21-gemmascope-res-16k:4183")
    print(f"  Looking for analogous features in 9B at comparable relative depth")
    print(f"  (layer 21/26 in 2B = ~81% depth; layer 34/42 in 9B = ~81%)")

    # Check if we found features at layers near 34 (~81% depth)
    late_layer_features = [
        f for f in topk_results
        if any(l >= 30 for l in f.get("layers_found_in", []))
    ]
    if late_layer_features:
        print(f"\n  Features at late layers (>=30) with SF/bridge activation:")
        for f in late_layer_features[:10]:
            print(f"    {f['layer']}:{f['index']}  act={f['total_activation']:.2f}  "
                  f"tokens={f['hit_tokens'][:5]}")

    analysis = {
        "total_explanation_features": len(explanation_results),
        "total_topk_features": len(topk_results),
        "features_found_by_both_methods": len(overlap),
        "overlap_features": [
            {"layer": l, "index": i} for l, i in sorted(overlap)
        ],
        "late_layer_features_count": len(late_layer_features),
    }

    return analysis


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 100)
    print("Novel Experiment 12: SF/Bridge Feature Search in Gemma 2 9B")
    print("=" * 100)
    print(f"  Model: {MODEL_ID_9B}")
    print(f"  Source set: {SOURCE_SET_9B}")
    print(f"  Layers to scan (topk): {LAYERS_TO_SCAN}")
    print(f"  Explanation queries: {len(EXPLANATION_QUERIES)}")
    print(f"  TopK texts: {len(TOPK_TEXTS)}")
    print()

    # Load API key and create client
    api_key = load_api_key()
    client = NeuronpediaClient(
        api_key=api_key,
        model_id=MODEL_ID_9B,
        source_set=SOURCE_SET_9B,
    )
    print(f"  Client: {client}")
    print()

    # ---- Phase 1: Test model availability ----
    print("=" * 80)
    print("PHASE 1: TESTING MODEL AVAILABILITY")
    print("=" * 80)

    available = test_model_availability(client)
    if not available:
        print("\n  Gemma 2 9B is NOT supported on Neuronpedia.")
        print("  This is expected -- Neuronpedia may not have GemmaScope SAEs")
        print("  for the 9B model.  Saving results and exiting.")

        output = {
            "experiment": "novel_12_9b_feature_search",
            "description": "Search for SF/bridge features in Gemma 2 9B",
            "model": MODEL_ID_9B,
            "source_set": SOURCE_SET_9B,
            "status": "model_not_available",
            "message": (
                "Gemma 2 9B is not available on Neuronpedia. "
                "GemmaScope SAEs may not have been released for this model size."
            ),
        }
        save_experiment_results(output, OUTPUT_PATH)
        print(f"\nResults saved to {OUTPUT_PATH}")
        client.close()
        return

    # ---- Phase 2: Explanation search ----
    print("\n" + "=" * 80)
    print("PHASE 2: EXPLANATION SEARCH")
    print("=" * 80)

    explanation_results = run_explanation_search(client)

    # ---- Phase 3: TopK-by-token search ----
    print("\n" + "=" * 80)
    print("PHASE 3: TOPK-BY-TOKEN SEARCH")
    print("=" * 80)

    topk_results = run_topk_search(client)

    # ---- Phase 4: Analysis ----
    analysis = analyze_and_print(explanation_results, topk_results)

    # Build output
    output = {
        "experiment": "novel_12_9b_feature_search",
        "description": (
            "Search for SF/bridge features in Gemma 2 9B via Neuronpedia API. "
            "Uses explanation search and topk-by-token inference."
        ),
        "model": MODEL_ID_9B,
        "source_set": SOURCE_SET_9B,
        "num_layers": NUM_LAYERS_9B,
        "layers_scanned_topk": LAYERS_TO_SCAN,
        "status": "completed",
        "explanation_queries": EXPLANATION_QUERIES,
        "topk_texts": TOPK_TEXTS,
        "sf_bridge_tokens": sorted(SF_BRIDGE_TOKENS),
        "analysis": analysis,
        "explanation_results": explanation_results,
        "topk_results": topk_results[:50],  # save top 50 to keep file size reasonable
        "comparison_note": (
            "In Gemma 2 2B, the primary SF/landmarks feature is "
            "21-gemmascope-res-16k:4183 at ~81% depth (layer 21/26). "
            "The analogous depth in 9B (42 layers) would be ~layer 34."
        ),
    }

    # Save results
    save_experiment_results(output, OUTPUT_PATH)
    print(f"\nResults saved to {OUTPUT_PATH}")

    # Summary
    print(f"\n  Explanation search found: {len(explanation_results)} features")
    print(f"  TopK search found: {len(topk_results)} features")
    print(f"  Features found by both: {analysis['features_found_by_both_methods']}")

    client.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
