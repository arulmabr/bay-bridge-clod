"""
Experiment g3_01: Neuronpedia API Test for Gemma 3 Models
=========================================================
Quick probe of which Neuronpedia API endpoints work for gemma-3-1b and
gemma-3-4b model IDs, across several source-string formats.

Outputs:
    data/gemma3_api_test.json — structured results for every combination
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
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_api_test.json"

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

MODEL_IDS = ["gemma-3-1b", "gemma-3-4b"]

# Source formats to try for each model — layer 13 variants
SOURCE_FORMATS = [
    "13-gemmascope-2-res-16k",
    "gemmascope-2-res-16k",
    "13-res-16k",
]

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

DELAY = 0.6  # seconds between calls — be polite


# ---------------------------------------------------------------------------
# Test functions — each returns (status_code, body_snippet, raw_json_or_None)
# ---------------------------------------------------------------------------

def _snippet(resp: requests.Response, n: int = 200) -> str:
    """Return first n chars of the response text."""
    txt = resp.text[:n]
    return txt


def test_feature_lookup(model_id: str, source: str) -> dict:
    url = f"{BASE_URL}/feature/{model_id}/{source}/100"
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        return {"status": r.status_code, "snippet": _snippet(r)}
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:200]}


def test_explanation_search(model_id: str) -> dict:
    url = f"{BASE_URL}/explanation/search-model"
    payload = {"modelId": model_id, "query": "San Francisco"}
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=30)
        return {"status": r.status_code, "snippet": _snippet(r)}
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:200]}


def test_search_topk(model_id: str, source: str) -> dict:
    url = f"{BASE_URL}/search-topk-by-token"
    payload = {
        "modelId": model_id,
        "source": source,
        "text": "The Bay Bridge connects San Francisco to Oakland",
        "numResults": 10,
        "ignoreBos": True,
        "densityThreshold": -1,
    }
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=60)
        return {"status": r.status_code, "snippet": _snippet(r)}
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:200]}


def test_steer(model_id: str, source: str) -> dict:
    url = f"{BASE_URL}/steer"
    payload = {
        "prompt": "My favorite city is",
        "modelId": model_id,
        "features": [
            {
                "modelId": model_id,
                "layer": source,
                "index": 100,
                "strength": 50,
            }
        ],
        "temperature": 0.5,
        "n_tokens": 50,
        "freq_penalty": 2,
        "seed": 42,
        "strength_multiplier": 4,
        "steer_method": "SIMPLE_ADDITIVE",
    }
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=60)
        return {"status": r.status_code, "snippet": _snippet(r)}
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:200]}


def test_activation(model_id: str, source: str) -> dict:
    url = f"{BASE_URL}/activation/new"
    payload = {
        "feature": {
            "modelId": model_id,
            "source": source,
            "index": "100",
        },
        "customText": "Hello world",
    }
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=60)
        return {"status": r.status_code, "snippet": _snippet(r)}
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:200]}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    all_results = []

    for model_id in MODEL_IDS:
        print(f"\n{'='*70}")
        print(f"  MODEL: {model_id}")
        print(f"{'='*70}")

        # --- (b) Explanation search: no source needed ---
        print(f"\n  [explanation_search] model={model_id}")
        res = test_explanation_search(model_id)
        row = {
            "endpoint": "explanation_search",
            "model": model_id,
            "source": "N/A",
            **res,
        }
        all_results.append(row)
        print(f"    status={res['status']}  snippet={res['snippet'][:120]}")
        time.sleep(DELAY)

        # --- Source-dependent endpoints ---
        for source in SOURCE_FORMATS:
            tag = f"model={model_id}  source={source}"

            # (a) Feature lookup
            print(f"\n  [feature_lookup] {tag}")
            res = test_feature_lookup(model_id, source)
            all_results.append({
                "endpoint": "feature_lookup",
                "model": model_id,
                "source": source,
                **res,
            })
            print(f"    status={res['status']}  snippet={res['snippet'][:120]}")
            time.sleep(DELAY)

            # (c) Search top-k
            print(f"  [search_topk]    {tag}")
            res = test_search_topk(model_id, source)
            all_results.append({
                "endpoint": "search_topk",
                "model": model_id,
                "source": source,
                **res,
            })
            print(f"    status={res['status']}  snippet={res['snippet'][:120]}")
            time.sleep(DELAY)

            # (d) Steer
            print(f"  [steer]          {tag}")
            res = test_steer(model_id, source)
            all_results.append({
                "endpoint": "steer",
                "model": model_id,
                "source": source,
                **res,
            })
            print(f"    status={res['status']}  snippet={res['snippet'][:120]}")
            time.sleep(DELAY)

            # (e) Activation
            print(f"  [activation]     {tag}")
            res = test_activation(model_id, source)
            all_results.append({
                "endpoint": "activation",
                "model": model_id,
                "source": source,
                **res,
            })
            print(f"    status={res['status']}  snippet={res['snippet'][:120]}")
            time.sleep(DELAY)

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n")
    print("=" * 90)
    print("  SUMMARY TABLE")
    print("=" * 90)
    header = f"{'Endpoint':<22} {'Model':<14} {'Source':<30} {'Status':<8}"
    print(header)
    print("-" * 90)
    for r in all_results:
        status = r["status"]
        marker = "OK" if status == 200 else f"FAIL({status})"
        src = r["source"] if r["source"] != "N/A" else "—"
        print(f"{r['endpoint']:<22} {r['model']:<14} {src:<30} {marker}")

    print("-" * 90)

    # Count successes
    ok_count = sum(1 for r in all_results if r["status"] == 200)
    total = len(all_results)
    print(f"\n  {ok_count}/{total} requests returned HTTP 200.\n")

    # -----------------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Results saved to {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()
