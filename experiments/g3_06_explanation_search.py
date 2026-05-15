"""
Experiment g3_06: Neuronpedia Explanation Search for Gemma 3 Models
===================================================================
Search for SAE features related to bridges, Bay Bridge, San Francisco, and
related queries in Gemma 3 model variants using Neuronpedia's explanation
search API.  Also try the global search-all endpoint.

Outputs:
    data/gemma3_explanation_search.json — all results (model-specific + global)
"""

import json
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_explanation_search.json"

# Parse API key from .env manually (no dotenv dependency required)
API_KEY = None
with open(ENV_PATH) as f:
    for line in f:
        line = line.strip()
        if line.startswith("NEURONPEDIA_API_KEY="):
            API_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
            break

if not API_KEY:
    raise RuntimeError("NEURONPEDIA_API_KEY not found in .env")

BASE_URL = "https://www.neuronpedia.org/api"

MODEL_IDS = [
    "gemma-3-1b",
    "gemma-3-4b",
    "gemma-3-1b-it",
]

QUERIES = [
    "Bay Bridge",
    "Golden Gate Bridge",
    "San Francisco",
    "bridge",
    "Bay Area",
    "Oakland",
]

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

DELAY = 1.0  # seconds between API calls


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_layer_number(sae_id: str) -> int | None:
    """Extract the numeric layer from an SAE identifier like '16-gemmascope-res-16k'."""
    if not sae_id:
        return None
    first_part = sae_id.split("-")[0]
    try:
        return int(first_part)
    except ValueError:
        return None


def _extract_features(data, query: str, model_id: str, source: str) -> list[dict]:
    """Parse the API response into a flat list of feature dicts."""
    # The API may return a list directly or {"results": [...]}
    if isinstance(data, list):
        explanations = data
    elif isinstance(data, dict):
        explanations = data.get("results", data.get("explanations", []))
    else:
        return []

    features = []
    for item in explanations:
        sae_id = item.get("layer", item.get("saeId", ""))
        layer_num = _parse_layer_number(sae_id)
        index_raw = item.get("index", "")
        try:
            index_int = int(index_raw)
        except (ValueError, TypeError):
            index_int = index_raw

        feat = {
            "model_id": model_id,
            "sae_id": sae_id,
            "layer": layer_num,
            "index": index_int,
            "description": item.get("description", "").strip(),
            "cosine_similarity": item.get("cosine_similarity"),
            "query": query,
            "source": source,  # "model-search" or "global-search"
        }
        features.append(feat)
    return features


def search_model(model_id: str, query: str) -> tuple[list[dict], int, str]:
    """POST to /api/explanation/search-model for a specific model and query.
    Returns (features, status_code, error_message).
    """
    url = f"{BASE_URL}/explanation/search-model"
    payload = {"modelId": model_id, "query": query, "offset": 0}
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return [], r.status_code, r.text[:300]
        data = r.json()
        features = _extract_features(data, query, model_id, "model-search")
        return features, r.status_code, ""
    except Exception as e:
        return [], -1, str(e)[:300]


def search_all(query: str) -> tuple[list[dict], int, str]:
    """POST to /api/explanation/search-all (global search across all models).
    Returns (features, status_code, error_message).
    """
    url = f"{BASE_URL}/explanation/search-all"
    payload = {"query": query, "offset": 0}
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return [], r.status_code, r.text[:300]
        data = r.json()
        # Global search — model_id comes from each item
        if isinstance(data, list):
            explanations = data
        elif isinstance(data, dict):
            explanations = data.get("results", data.get("explanations", []))
        else:
            return [], r.status_code, "unexpected response format"

        features = []
        for item in explanations:
            mid = item.get("modelId", item.get("model_id", "unknown"))
            sae_id = item.get("layer", item.get("saeId", ""))
            layer_num = _parse_layer_number(sae_id)
            index_raw = item.get("index", "")
            try:
                index_int = int(index_raw)
            except (ValueError, TypeError):
                index_int = index_raw
            feat = {
                "model_id": mid,
                "sae_id": sae_id,
                "layer": layer_num,
                "index": index_int,
                "description": item.get("description", "").strip(),
                "cosine_similarity": item.get("cosine_similarity"),
                "query": query,
                "source": "global-search",
            }
            features.append(feat)
        return features, r.status_code, ""
    except Exception as e:
        return [], -1, str(e)[:300]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_features: list[dict] = []
    model_status: dict[str, dict] = {}  # model_id -> {works, total_hits, errors}
    global_search_status: dict = {"works": False, "total_hits": 0, "errors": []}

    # =======================================================================
    # Part 1: Model-specific explanation search
    # =======================================================================
    print("=" * 80)
    print("  PART 1: Model-specific explanation search")
    print("=" * 80)

    for model_id in MODEL_IDS:
        print(f"\n--- Model: {model_id} ---")
        model_status[model_id] = {"works": False, "total_hits": 0, "errors": []}

        for i, query in enumerate(QUERIES):
            print(f"  [{i+1}/{len(QUERIES)}] query={query!r} ... ", end="", flush=True)
            features, status, err = search_model(model_id, query)

            if status == 200:
                model_status[model_id]["works"] = True
                model_status[model_id]["total_hits"] += len(features)
                all_features.extend(features)
                print(f"{len(features)} features (HTTP {status})")
            else:
                model_status[model_id]["errors"].append(
                    {"query": query, "status": status, "error": err}
                )
                print(f"FAILED (HTTP {status}): {err[:100]}")

            time.sleep(DELAY)

    # =======================================================================
    # Part 2: Global search (search-all) — filter for Gemma 3 results
    # =======================================================================
    print(f"\n{'=' * 80}")
    print("  PART 2: Global search (search-all endpoint)")
    print("=" * 80)

    global_all_features: list[dict] = []
    for i, query in enumerate(QUERIES):
        print(f"  [{i+1}/{len(QUERIES)}] query={query!r} ... ", end="", flush=True)
        features, status, err = search_all(query)

        if status == 200:
            global_search_status["works"] = True
            global_search_status["total_hits"] += len(features)
            global_all_features.extend(features)
            # Count how many are Gemma 3 models
            g3_hits = [f for f in features if "gemma-3" in str(f.get("model_id", "")).lower()]
            print(f"{len(features)} total, {len(g3_hits)} gemma-3 (HTTP {status})")
        else:
            global_search_status["errors"].append(
                {"query": query, "status": status, "error": err}
            )
            print(f"FAILED (HTTP {status}): {err[:100]}")

        time.sleep(DELAY)

    # Add global-search Gemma 3 features to the combined list
    g3_global = [f for f in global_all_features if "gemma-3" in str(f.get("model_id", "")).lower()]
    all_features.extend(g3_global)

    # =======================================================================
    # De-duplicate by (model_id, sae_id, index) — keep first, merge queries
    # =======================================================================
    key_map: dict[tuple, dict] = {}
    for feat in all_features:
        key = (feat["model_id"], feat["sae_id"], feat["index"])
        if key not in key_map:
            feat["queries"] = [feat.pop("query")]
            key_map[key] = feat
        else:
            q = feat["query"]
            if q not in key_map[key]["queries"]:
                key_map[key]["queries"].append(q)
    unique = list(key_map.values())

    # Sort by model_id, layer, index
    def sort_key(f):
        mid = f.get("model_id", "")
        layer = f.get("layer")
        idx = f.get("index")
        return (
            mid,
            layer if isinstance(layer, (int, float)) else 9999,
            idx if isinstance(idx, (int, float)) else 9999,
        )
    unique.sort(key=sort_key)

    # =======================================================================
    # Save results
    # =======================================================================
    output_data = {
        "metadata": {
            "model_ids_tested": MODEL_IDS,
            "queries": QUERIES,
            "model_status": model_status,
            "global_search_status": global_search_status,
            "total_raw_hits": len(all_features),
            "total_unique_features": len(unique),
            "global_search_all_models": len(global_all_features),
            "global_search_gemma3_only": len(g3_global),
        },
        "features": unique,
        "global_search_all": global_all_features,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output_data, fp, indent=2, default=str)
    print(f"\nSaved results to {OUTPUT_PATH}")

    # =======================================================================
    # Summary
    # =======================================================================
    print(f"\n{'=' * 80}")
    print("  SUMMARY")
    print("=" * 80)

    # Which model IDs work?
    print("\n  Model ID support for explanation search:")
    for mid, info in model_status.items():
        status_str = "WORKS" if info["works"] else "NOT AVAILABLE"
        print(f"    {mid:<20} {status_str}  ({info['total_hits']} raw hits)")
        if info["errors"]:
            for e in info["errors"][:2]:
                print(f"      -> error on {e['query']!r}: HTTP {e['status']}")

    # Global search
    gs = global_search_status
    gs_str = "WORKS" if gs["works"] else "NOT AVAILABLE"
    print(f"\n  Global search (search-all): {gs_str}  ({gs['total_hits']} total hits)")
    if gs["errors"]:
        for e in gs["errors"][:2]:
            print(f"    -> error on {e['query']!r}: HTTP {e['status']}")

    # Gemma 3 features found
    print(f"\n  Gemma 3 features found:")
    print(f"    From model-specific search: {sum(s['total_hits'] for s in model_status.values())} raw")
    print(f"    From global search (gemma-3 only): {len(g3_global)}")
    print(f"    Total unique Gemma 3 features: {len(unique)}")

    # Break down by model
    by_model: dict[str, list] = {}
    for f in unique:
        mid = f.get("model_id", "unknown")
        by_model.setdefault(mid, []).append(f)
    for mid, feats in sorted(by_model.items()):
        print(f"    {mid}: {len(feats)} unique features")

    # Comparison with Gemma 2 2B
    print(f"\n  Comparison with Gemma 2 2B:")
    print(f"    Gemma 2 2B: 125 unique features (from experiment 01)")
    print(f"    Gemma 3 (all variants): {len(unique)} unique features")
    if len(unique) == 0:
        print("    -> Gemma 3 SAEs may not yet be indexed on Neuronpedia")
    elif len(unique) < 125:
        print(f"    -> {125 - len(unique)} fewer features than Gemma 2 2B")
    else:
        print(f"    -> {len(unique) - 125} more features than Gemma 2 2B")

    # Print feature table if any found
    if unique:
        print(f"\n  {'=' * 110}")
        print(f"  {'Model':<18} {'Layer':>5}  {'Index':>6}  {'SAE ID':<30} {'Description':<40} {'Score':>6}  Queries")
        print(f"  {'-' * 110}")
        for feat in unique[:50]:  # Cap at 50 for readability
            mid = feat.get("model_id", "?")[:16]
            layer = feat.get("layer", "?")
            idx = feat.get("index", "?")
            sae = feat.get("sae_id", "")[:28]
            desc = feat.get("description", "")[:38]
            score = feat.get("cosine_similarity")
            score_str = f"{score:.3f}" if isinstance(score, (int, float)) else "?"
            queries = ", ".join(feat.get("queries", []))
            print(f"  {mid:<18} {str(layer):>5}  {str(idx):>6}  {sae:<30} {desc:<40} {score_str:>6}  {queries}")
        if len(unique) > 50:
            print(f"  ... ({len(unique) - 50} more features not shown)")
        print(f"  {'=' * 110}")
    else:
        print("\n  No Gemma 3 features found via explanation search.")

    # Also show what models appear in global search
    if global_all_features:
        global_models = set(f.get("model_id", "unknown") for f in global_all_features)
        print(f"\n  Models found in global search-all results:")
        for gm in sorted(global_models):
            count = sum(1 for f in global_all_features if f.get("model_id") == gm)
            is_g3 = " <-- GEMMA 3" if "gemma-3" in gm.lower() else ""
            print(f"    {gm}: {count} hits{is_g3}")


if __name__ == "__main__":
    main()
