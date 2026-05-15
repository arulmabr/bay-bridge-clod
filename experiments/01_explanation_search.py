"""
Experiment 01: Neuronpedia Explanation Search
=============================================
Search for SAE features related to bridges, Bay Bridge, San Francisco, and Oakland
in the gemma-2-2b model using Neuronpedia's explanation search API.

Outputs:
    data/explanation_search_results.json — de-duplicated feature list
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

API_URL = "https://www.neuronpedia.org/api/explanation/search-model"
MODEL_ID = "gemma-2-2b"

QUERIES = [
    "Bay Bridge",
    "Golden Gate Bridge",
    "San Francisco",
    "Oakland",
    "bridge",
    "Bay Area",
    "suspension bridge",
    "San Francisco Bay",
]

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

DELAY_SECONDS = 1.0  # polite delay between API calls

OUTPUT_PATH = PROJECT_ROOT / "data" / "explanation_search_results.json"

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _parse_layer_number(sae_id: str) -> int | None:
    """Extract the numeric layer from an SAE identifier like '16-gemmascope-res-65k'."""
    if not sae_id:
        return None
    first_part = sae_id.split("-")[0]
    try:
        return int(first_part)
    except ValueError:
        return None


def search_query(query: str) -> list[dict]:
    """Hit the Neuronpedia explanation search endpoint for one query."""
    payload = {
        "modelId": MODEL_ID,
        "query": query,
        "offset": 0,
    }
    resp = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    results = []
    # The API returns {"results": [...]} where each item has:
    #   layer  – SAE identifier, e.g. "16-gemmascope-res-65k"
    #   index  – feature index (string)
    #   description – human-readable explanation
    #   cosine_similarity – relevance score
    explanations = data if isinstance(data, list) else data.get("results", data.get("explanations", []))
    for item in explanations:
        sae_id = item.get("layer", "")            # e.g. "16-gemmascope-res-65k"
        layer_num = _parse_layer_number(sae_id)    # e.g. 16
        index_raw = item.get("index", "")
        try:
            index_int = int(index_raw)
        except (ValueError, TypeError):
            index_int = index_raw

        feature = {
            "sae_id": sae_id,
            "layer": layer_num,
            "index": index_int,
            "description": item.get("description", "").strip(),
            "cosine_similarity": item.get("cosine_similarity"),
            "query": query,
        }
        results.append(feature)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_results: list[dict] = []

    for i, query in enumerate(QUERIES):
        print(f"[{i+1}/{len(QUERIES)}] Searching: {query!r} ... ", end="", flush=True)
        try:
            hits = search_query(query)
            print(f"{len(hits)} results")
            all_results.extend(hits)
        except requests.HTTPError as exc:
            print(f"HTTP error: {exc}")
        except Exception as exc:
            print(f"Error: {exc}")

        if i < len(QUERIES) - 1:
            time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # De-duplicate by (sae_id, index) — keep first occurrence (preserves
    # the query that originally found it).  When the same feature is
    # found by multiple queries, store *all* matching queries.
    # ------------------------------------------------------------------
    key_map: dict[tuple, dict] = {}
    for feat in all_results:
        key = (feat["sae_id"], feat["index"])
        if key not in key_map:
            feat["queries"] = [feat.pop("query")]
            key_map[key] = feat
        else:
            q = feat["query"]
            if q not in key_map[key]["queries"]:
                key_map[key]["queries"].append(q)
    unique = list(key_map.values())

    # Sort by layer then index
    def sort_key(f):
        layer = f.get("layer")
        idx = f.get("index")
        return (layer if isinstance(layer, (int, float)) else 9999,
                idx if isinstance(idx, (int, float)) else 9999)

    unique.sort(key=sort_key)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as fp:
        json.dump(unique, fp, indent=2, default=str)
    print(f"\nSaved {len(unique)} unique features to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Print summary table
    # ------------------------------------------------------------------
    col_w = 110
    print(f"\n{'=' * col_w}")
    print(f"{'Layer':>5}  {'Index':>6}  {'SAE ID':<34} {'Description':<50} {'Queries'}")
    print(f"{'-' * col_w}")
    for feat in unique:
        layer = feat.get("layer", "?")
        idx = feat.get("index", "?")
        sae = feat.get("sae_id", "")[:32]
        desc = feat.get("description", "")[:48]
        queries = ", ".join(feat.get("queries", []))
        print(f"{str(layer):>5}  {str(idx):>6}  {sae:<34} {desc:<50} {queries}")
    print(f"{'=' * col_w}")
    print(f"Total unique features: {len(unique)}")
    print(f"Total raw results (before de-dup): {len(all_results)}")


if __name__ == "__main__":
    main()
