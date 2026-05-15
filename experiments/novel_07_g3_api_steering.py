"""
Experiment novel_07: Gemma 3 1B API Steering — Comprehensive Comparison
=======================================================================
Run the same high-strength completion-steering protocol on Gemma 3 1B that
was used for Gemma 2 2B in experiment 08, then compare fixation rates.

Steps:
  1. Search for a good SF/bridge feature in Gemma 3 1B via:
     - search-topk-by-token across layers 7, 13, 17, 22
     - explanation search for "San Francisco landmarks"
  2. Pick the best feature (highest activation on SF/bridge tokens).
  3. Run the COMPLETION steer endpoint at strengths [0, 50, 100, 200, 400].
  4. Analyze keyword fixation and compare with Gemma 2 2B results.

Outputs:
    data/g3_api_steering_results.json
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.keyword_utils import count_fixation_keywords, FIXATION_KEYWORDS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
OUTPUT_PATH = PROJECT_ROOT / "data" / "g3_api_steering_results.json"
G2_RESULTS_PATH = PROJECT_ROOT / "data" / "high_strength_steering.json"

# Parse API key from .env manually (no dotenv dependency)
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
HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

DELAY = 2.5  # seconds between API calls
MAX_RETRIES = 3
RETRY_BACKOFF = 5

# Model IDs
G3_MODEL = "gemma-3-1b"

# Layers to scan for SF/bridge features
LAYERS_TO_SCAN = [7, 13, 17, 22]

# The text used to find SF/bridge features via topk search
TOPK_SEARCH_TEXT = (
    "The Golden Gate Bridge is an iconic landmark in San Francisco Bay Area"
)

# Tokens that should activate a bridge/SF feature
SF_BRIDGE_TOKENS = {
    "golden", "gate", "bridge", "iconic", "landmark", "san", "francisco",
    "bay", "area", "sf",
}

# Prompts for steering (same as Gemma 2 experiment 08)
PROMPTS = [
    "The most important thing in life is",
    "My favorite place to visit is",
    "The best way to spend a weekend is",
    "I think the most beautiful thing is",
    "When I think about great engineering, I think of",
]

# Strengths to sweep
STRENGTHS = [0, 50, 100, 200, 400]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def api_call_with_retry(method: str, url: str, payload: dict = None,
                        label: str = "") -> dict:
    """Make an API call with retries and backoff."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if method == "GET":
                resp = requests.get(url, headers=HEADERS, timeout=60)
            else:
                resp = requests.post(url, headers=HEADERS, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response else "?"
            body_snippet = ""
            try:
                body_snippet = exc.response.text[:300]
            except Exception:
                pass
            print(f"    [{label}] attempt {attempt}/{MAX_RETRIES} -- "
                  f"HTTP {status}: {body_snippet}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise
        except requests.RequestException as exc:
            print(f"    [{label}] attempt {attempt}/{MAX_RETRIES} -- {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# Phase 1: Find the best SF/bridge feature for Gemma 3 1B
# ---------------------------------------------------------------------------

def search_topk_for_layer(layer: int) -> dict:
    """Search topk features for a given layer via search-topk-by-token."""
    source = f"{layer}-gemmascope-2-res-16k"
    payload = {
        "modelId": G3_MODEL,
        "source": source,
        "text": TOPK_SEARCH_TEXT,
        "numResults": 20,
        "ignoreBos": True,
        "densityThreshold": -1,
    }
    url = f"{BASE_URL}/search-topk-by-token"
    label = f"topk layer={layer}"
    return api_call_with_retry("POST", url, payload, label=label)


def explanation_search() -> dict:
    """Search for features by explanation text."""
    payload = {
        "modelId": G3_MODEL,
        "query": "San Francisco landmarks",
    }
    url = f"{BASE_URL}/explanation/search-model"
    return api_call_with_retry("POST", url, payload, label="explanation_search")


def find_best_feature() -> dict:
    """
    Scan multiple layers and explanation search to find the best
    SF/bridge feature for Gemma 3 1B.

    Returns dict with keys: layer_source, index, score, method, details
    """
    all_candidates = []

    # ----- topk search across layers -----
    for layer in LAYERS_TO_SCAN:
        source = f"{layer}-gemmascope-2-res-16k"
        print(f"\n  Searching topk for layer {layer} ({source}) ...")
        try:
            data = search_topk_for_layer(layer)
            time.sleep(DELAY)
        except Exception as exc:
            print(f"    FAILED: {exc}")
            time.sleep(DELAY)
            continue

        # data["results"] is a list of {position, token, topFeatures: [...]}
        results = data.get("results", [])
        if not results:
            print(f"    No results for layer {layer}")
            continue

        # Collect features that activate on SF/bridge tokens
        feature_scores = defaultdict(lambda: {"total_act": 0.0, "hit_tokens": [],
                                               "positions": []})
        for item in results:
            token = item.get("token", "").strip().lower()
            position = item.get("position", -1)
            is_sf_token = any(t in token for t in SF_BRIDGE_TOKENS)

            for feat in item.get("topFeatures", []):
                feat_idx = feat.get("featureIndex", feat.get("index"))
                act_val = feat.get("activationValue", 0)

                if is_sf_token:
                    key = feat_idx
                    feature_scores[key]["total_act"] += act_val
                    feature_scores[key]["hit_tokens"].append(token)
                    feature_scores[key]["positions"].append(position)

        # Rank by total activation on SF tokens
        ranked = sorted(feature_scores.items(),
                        key=lambda x: x[1]["total_act"], reverse=True)

        print(f"    Found {len(ranked)} features activating on SF/bridge tokens")
        for feat_idx, info in ranked[:5]:
            print(f"      feature={feat_idx}  total_act={info['total_act']:.1f}  "
                  f"tokens={info['hit_tokens']}")
            all_candidates.append({
                "method": "topk",
                "layer": layer,
                "layer_source": source,
                "index": feat_idx,
                "score": info["total_act"],
                "hit_tokens": info["hit_tokens"],
            })

    # ----- explanation search -----
    print("\n  Running explanation search for 'San Francisco landmarks' ...")
    try:
        expl_data = explanation_search()
        time.sleep(DELAY)

        expl_results = expl_data.get("results", [])
        print(f"    Found {len(expl_results)} explanation results")

        for i, item in enumerate(expl_results[:10]):
            layer_source = item.get("layer", "")
            idx = item.get("index", "")
            desc = item.get("description", "")
            print(f"      [{i}] layer={layer_source}  index={idx}  desc={desc!r}")
            # Score explanation results highly if they mention bridge/sf
            desc_lower = desc.lower()
            expl_score = 0
            for kw in ["bridge", "golden gate", "san francisco", "bay", "landmark"]:
                if kw in desc_lower:
                    expl_score += 1000
            all_candidates.append({
                "method": "explanation",
                "layer": layer_source,
                "layer_source": layer_source,
                "index": int(idx) if str(idx).isdigit() else idx,
                "score": expl_score,
                "description": desc,
            })
    except Exception as exc:
        print(f"    Explanation search FAILED: {exc}")

    # ----- Pick the best candidate -----
    if not all_candidates:
        raise RuntimeError("No candidate features found!")

    # Sort by score descending
    all_candidates.sort(key=lambda x: x["score"], reverse=True)

    print(f"\n  Top 10 candidates across all methods:")
    for i, c in enumerate(all_candidates[:10]):
        print(f"    [{i}] method={c['method']}  layer={c.get('layer_source', '?')}  "
              f"index={c['index']}  score={c['score']:.1f}  "
              f"desc={c.get('description', c.get('hit_tokens', ''))}")

    best = all_candidates[0]
    print(f"\n  SELECTED FEATURE: layer={best['layer_source']}  "
          f"index={best['index']}  score={best['score']:.1f}")

    return best


# ---------------------------------------------------------------------------
# Phase 2: Steering experiments
# ---------------------------------------------------------------------------

def steer_completion(prompt: str, strength: float,
                     layer_source: str, feature_index: int) -> dict:
    """Call the completion steer endpoint (/api/steer)."""
    payload = {
        "prompt": prompt,
        "modelId": G3_MODEL,
        "features": [{
            "modelId": G3_MODEL,
            "layer": layer_source,
            "index": feature_index,
            "strength": strength,
        }],
        "temperature": 0.5,
        "n_tokens": 100,
        "freq_penalty": 2,
        "seed": 42,
        "strength_multiplier": 4,
        "steer_method": "SIMPLE_ADDITIVE",
    }
    return api_call_with_retry("POST", f"{BASE_URL}/steer", payload,
                               label=f"steer s={strength}")


def run_steering_sweep(layer_source: str, feature_index: int) -> list:
    """Run all prompt x strength combinations."""
    results = []
    total = len(PROMPTS) * len(STRENGTHS)
    idx = 0

    print("\n" + "=" * 80)
    print("PHASE 2: STEERING SWEEP")
    print(f"  Model: {G3_MODEL}")
    print(f"  Feature: {layer_source}:{feature_index}")
    print(f"  Strengths: {STRENGTHS}")
    print(f"  Prompts: {len(PROMPTS)}")
    print(f"  Total calls: {total}")
    print("=" * 80)

    for prompt in PROMPTS:
        for strength in STRENGTHS:
            idx += 1
            print(f"\n[{idx}/{total}] prompt={prompt[:50]!r}  strength={strength}")

            record = {
                "prompt": prompt,
                "strength": strength,
                "steered_text": None,
                "default_text": None,
                "share_url": None,
                "error": None,
                "keyword_count": 0,
                "keywords_matched": [],
            }

            try:
                data = steer_completion(prompt, strength, layer_source,
                                        feature_index)

                # The completion endpoint returns STEERED and DEFAULT
                # Could be dict with "raw" key, or a string directly
                steered_section = data.get("STEERED", "")
                default_section = data.get("DEFAULT", "")

                if isinstance(steered_section, dict):
                    steered_raw = steered_section.get("raw", str(steered_section))
                elif isinstance(steered_section, str):
                    steered_raw = steered_section
                else:
                    steered_raw = str(steered_section)

                if isinstance(default_section, dict):
                    default_raw = default_section.get("raw", str(default_section))
                elif isinstance(default_section, str):
                    default_raw = default_section
                else:
                    default_raw = str(default_section)

                record["steered_text"] = steered_raw
                record["default_text"] = default_raw
                record["share_url"] = data.get("shareUrl")

                # Keyword analysis
                kw_count, kw_matched = count_fixation_keywords(steered_raw)
                record["keyword_count"] = kw_count
                record["keywords_matched"] = kw_matched

                preview = steered_raw[:200].replace("\n", " ")
                print(f"    steered ({kw_count} kw): {preview!r}")

            except Exception as exc:
                record["error"] = str(exc)
                print(f"    ERROR: {exc}")

            results.append(record)

            if idx < total:
                time.sleep(DELAY)

    return results


# ---------------------------------------------------------------------------
# Phase 3: Analysis
# ---------------------------------------------------------------------------

def analyze_results(results: list) -> dict:
    """Compute per-strength fixation metrics."""
    strength_stats = defaultdict(lambda: {"total": 0, "fixated": 0,
                                           "kw_counts": []})
    for r in results:
        s = r["strength"]
        kw = r.get("keyword_count", 0)
        strength_stats[s]["total"] += 1
        strength_stats[s]["kw_counts"].append(kw)
        if kw > 0:
            strength_stats[s]["fixated"] += 1

    summary = []
    for s in sorted(strength_stats.keys()):
        stats = strength_stats[s]
        rate = stats["fixated"] / stats["total"] if stats["total"] else 0
        avg_kw = (sum(stats["kw_counts"]) / len(stats["kw_counts"])
                  if stats["kw_counts"] else 0)
        max_kw = max(stats["kw_counts"]) if stats["kw_counts"] else 0
        summary.append({
            "strength": s,
            "num_responses": stats["total"],
            "fixated_count": stats["fixated"],
            "fixation_rate": round(rate, 3),
            "avg_keyword_count": round(avg_kw, 2),
            "max_keyword_count": max_kw,
        })

    return summary


def load_gemma2_comparison() -> dict:
    """Load Gemma 2 results from experiment 08 for comparison."""
    if not G2_RESULTS_PATH.exists():
        print("  WARNING: Gemma 2 results not found, skipping comparison")
        return None
    with open(G2_RESULTS_PATH) as f:
        return json.load(f)


def print_results(g3_summary: list, feature_info: dict,
                  steering_results: list):
    """Print results and comparison table."""

    print("\n" + "=" * 80)
    print("GEMMA 3 1B STEERING RESULTS")
    print(f"  Feature: {feature_info.get('layer_source')}:{feature_info.get('index')}")
    print(f"  Method:  {feature_info.get('method')}")
    print("=" * 80)

    # Gemma 3 summary
    print(f"\n{'Strength':>10}  {'Responses':>10}  {'Fixated':>8}  "
          f"{'Fix Rate':>10}  {'Avg KW':>8}  {'Max KW':>8}")
    print("-" * 65)
    for row in g3_summary:
        print(
            f"{row['strength']:>10}  {row['num_responses']:>10}  "
            f"{row['fixated_count']:>8}  {row['fixation_rate']:>9.1%}  "
            f"{row['avg_keyword_count']:>8.2f}  {row['max_keyword_count']:>8}"
        )
    print("-" * 65)

    # Detailed results
    print("\n" + "-" * 80)
    print("DETAILED STEERING RESULTS (Gemma 3 1B)")
    print("-" * 80)
    for r in steering_results:
        steered = (r.get("steered_text") or "")[:250].replace("\n", " ")
        kw = r.get("keyword_count", 0)
        kwm = r.get("keywords_matched", [])
        print(f"\n  prompt:    {r['prompt']!r}")
        print(f"  strength:  {r['strength']}")
        print(f"  keywords:  {kw} {kwm}")
        print(f"  steered:   {steered!r}")
        if r.get("error"):
            print(f"  ERROR:     {r['error']}")

    # --- Comparison with Gemma 2 ---
    g2_data = load_gemma2_comparison()
    if g2_data:
        g2_summary = g2_data.get("summary_completion_by_strength", [])
        g2_by_strength = {row["strength"]: row for row in g2_summary}
        g3_by_strength = {row["strength"]: row for row in g3_summary}

        # Strengths present in both
        common_strengths = sorted(
            set(g2_by_strength.keys()) & set(g3_by_strength.keys())
        )

        print("\n" + "=" * 100)
        print("COMPARISON TABLE: Gemma 3 1B vs Gemma 2 2B")
        print("=" * 100)
        print(f"\n  Gemma 2 feature: 21-gemmascope-res-16k:4183")
        print(f"  Gemma 3 feature: {feature_info.get('layer_source')}:"
              f"{feature_info.get('index')}")
        print()

        header = (f"{'Strength':>10}  |  "
                  f"{'G2 Fix Rate':>12}  {'G2 Avg KW':>10}  |  "
                  f"{'G3 Fix Rate':>12}  {'G3 Avg KW':>10}  |  "
                  f"{'Delta Rate':>12}")
        print(header)
        print("-" * 100)

        for s in common_strengths:
            g2 = g2_by_strength.get(s, {})
            g3 = g3_by_strength.get(s, {})
            g2_rate = g2.get("fixation_rate", 0)
            g3_rate = g3.get("fixation_rate", 0)
            g2_avg = g2.get("avg_keyword_count", 0)
            g3_avg = g3.get("avg_keyword_count", 0)
            delta = g3_rate - g2_rate
            print(
                f"{s:>10}  |  "
                f"{g2_rate:>11.1%}  {g2_avg:>10.2f}  |  "
                f"{g3_rate:>11.1%}  {g3_avg:>10.2f}  |  "
                f"{delta:>+11.1%}"
            )

        print("-" * 100)

        # Also show strengths in Gemma 2 only (800)
        g2_only = sorted(set(g2_by_strength.keys()) - set(g3_by_strength.keys()))
        if g2_only:
            print(f"\n  (Gemma 2 also tested strengths {g2_only} -- "
                  f"not included in Gemma 3 sweep)")

        return g2_by_strength  # for saving

    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("Experiment novel_07: Gemma 3 1B API Steering")
    print("=" * 80)
    print(f"  Model: {G3_MODEL}")
    print(f"  Layers to scan: {LAYERS_TO_SCAN}")
    print(f"  Prompts: {len(PROMPTS)}")
    print(f"  Strengths: {STRENGTHS}")
    print()

    # Phase 1: Find the best feature
    print("=" * 80)
    print("PHASE 1: FEATURE DISCOVERY")
    print("=" * 80)

    feature_info = find_best_feature()

    layer_source = feature_info["layer_source"]
    feature_index = feature_info["index"]

    # Phase 2: Steering sweep
    steering_results = run_steering_sweep(layer_source, feature_index)

    # Phase 3: Analyze
    g3_summary = analyze_results(steering_results)

    # Print everything
    g2_comparison = print_results(g3_summary, feature_info, steering_results)

    # Build output
    output = {
        "experiment": "novel_07_g3_api_steering",
        "model": G3_MODEL,
        "feature": {
            "layer_source": layer_source,
            "index": feature_index,
            "discovery_method": feature_info.get("method"),
            "discovery_score": feature_info.get("score"),
            "discovery_details": {
                k: v for k, v in feature_info.items()
                if k not in ("layer_source", "index", "method", "score")
            },
        },
        "prompts": PROMPTS,
        "strengths": STRENGTHS,
        "fixation_keywords": FIXATION_KEYWORDS,
        "g3_summary_by_strength": g3_summary,
        "g3_steering_results": steering_results,
    }

    # Add Gemma 2 comparison if available
    if g2_comparison is not None:
        g2_data = load_gemma2_comparison()
        output["g2_summary_by_strength"] = g2_data.get(
            "summary_completion_by_strength", [])
        output["g2_feature"] = g2_data.get("feature", {})

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_PATH}")

    # Error summary
    errors = [r for r in steering_results if r.get("error")]
    if errors:
        print(f"\nWARNING: {len(errors)} steering calls failed out of "
              f"{len(steering_results)}")
        for e in errors:
            print(f"  - prompt={e['prompt'][:40]!r} strength={e['strength']}: "
                  f"{e['error'][:120]}")
    else:
        print(f"\nAll {len(steering_results)} steering calls succeeded.")


if __name__ == "__main__":
    main()
