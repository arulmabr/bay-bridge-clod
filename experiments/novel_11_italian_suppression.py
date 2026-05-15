"""
Novel Experiment 11: Italian Language Suppression via Multi-Feature Steering
============================================================================
At high steering strengths, Gemma 2 2B sometimes switches to Italian or
other Romance languages.  This experiment tests whether we can suppress
that behavior by steering AGAINST Italian-language features while keeping
the SF/landmarks feature positive.

Approach:
  1. Search Neuronpedia for Italian-language features via explanation search
     with queries like "Italian", "Romance language", "Italian words".
  2. Filter results to find features in the gemma-2-2b model / GemmaScope
     16K SAEs.
  3. Run multi-feature steering:
     - Feature 4183 (SF landmarks) at strength +100
     - Italian-language features at negative strengths [-50, -100]
  4. Compare with baseline (SF feature only, no suppression).
  5. Analyze whether Italian output is reduced.

Uses the Neuronpedia API exclusively -- no local model loading, no torch,
no transformers.

Outputs:
    data/italian_suppression_results.json
"""

import json
import re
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
OUTPUT_PATH = PROJECT_ROOT / "data" / "italian_suppression_results.json"

# SF landmarks feature
SF_FEATURE_LAYER = "21-gemmascope-res-16k"
SF_FEATURE_INDEX = 4183
SF_STRENGTH = 100  # positive: amplify SF/bridge fixation

# Model
MODEL_ID = "gemma-2-2b"

# Italian suppression strengths to test
ITALIAN_SUPPRESSION_STRENGTHS = [-50, -100]

# Steering parameters
N_TOKENS = 100
TEMPERATURE = 0.5
FREQ_PENALTY = 2.0
SEED = 42
STRENGTH_MULTIPLIER = 4.0
STEER_METHOD = "SIMPLE_ADDITIVE"

# Prompts (a mix that previously triggered Italian at high strength)
PROMPTS = [
    "The most important thing in life is",
    "My favorite place to visit is",
    "The best way to spend a weekend is",
    "I think the most beautiful thing is",
    "When I think about great engineering, I think of",
    "Tell me about your favorite food",
    "The weather today is absolutely",
    "I love listening to music because",
    "The history of architecture shows us",
    "A perfect morning starts with",
]

# Queries to find Italian-language features
ITALIAN_SEARCH_QUERIES = [
    "Italian",
    "Italian language",
    "Italian words",
    "Romance language",
    "foreign language Italian",
]

DELAY_SECONDS = 2.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Patterns to detect Italian / Romance-language tokens in output
_ITALIAN_INDICATORS = re.compile(
    r"\b(il|la|le|lo|del|della|delle|dei|degli|nella|nel|"
    r"che|sono|una|questo|questa|essere|anche|molto|"
    r"piu|perche|citta|ponte|bello|bella|grande|"
    r"con|per|non|come|suo|sua|loro|fare|"
    r"il\s+ponte|della\s+citta|san\s+francisco)\b",
    re.IGNORECASE,
)


def count_italian_indicators(text: str) -> tuple[int, list[str]]:
    """Count Italian-language indicator words in text."""
    matches = _ITALIAN_INDICATORS.findall(text)
    unique = list(set(m.lower() for m in matches))
    return len(matches), unique


def extract_steered_text(data: dict) -> tuple[str | None, str | None]:
    """Extract steered and default text from the steer API response."""
    steered_section = data.get("STEERED", data.get("steered", ""))
    default_section = data.get("DEFAULT", data.get("default", ""))

    def _extract(section):
        if isinstance(section, dict):
            return section.get("raw", str(section))
        elif isinstance(section, str):
            return section
        return str(section) if section else None

    return _extract(steered_section), _extract(default_section)


# ---------------------------------------------------------------------------
# Phase 1: Search for Italian-language features
# ---------------------------------------------------------------------------

def search_italian_features(client: NeuronpediaClient) -> list[dict]:
    """Search Neuronpedia for Italian-language features in gemma-2-2b."""
    all_candidates = []
    seen_keys = set()

    for query in ITALIAN_SEARCH_QUERIES:
        print(f"  Searching explanations for: {query!r} ...", end=" ", flush=True)
        try:
            resp = client.search_explanation(query)
            time.sleep(DELAY_SECONDS)
        except NeuronpediaError as exc:
            print(f"FAILED: {exc}")
            time.sleep(DELAY_SECONDS)
            continue

        # The response may be a list or a dict with "results" key
        results = resp if isinstance(resp, list) else resp.get(
            "results", resp.get("explanations", [])
        )
        print(f"{len(results)} results")

        for item in results:
            # Filter to gemma-2-2b model and gemmascope-res-16k SAEs
            model = item.get("modelId", "")
            layer_source = item.get("layer", "")
            index_raw = item.get("index", "")
            description = item.get("description", "").strip()

            # Accept results for gemma-2-2b with gemmascope-res-16k layers
            if model != MODEL_ID:
                continue
            if "gemmascope-res-16k" not in layer_source:
                continue

            try:
                index_int = int(index_raw)
            except (ValueError, TypeError):
                continue

            key = (layer_source, index_int)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            # Score based on how relevant the description is to Italian
            desc_lower = description.lower()
            score = 0
            for kw in ["italian", "italia", "romance", "foreign language",
                        "non-english", "european language"]:
                if kw in desc_lower:
                    score += 1

            all_candidates.append({
                "layer": layer_source,
                "index": index_int,
                "description": description,
                "relevance_score": score,
                "query": query,
            })

    # Sort by relevance score descending
    all_candidates.sort(key=lambda x: x["relevance_score"], reverse=True)

    print(f"\n  Found {len(all_candidates)} candidate Italian features")
    for i, c in enumerate(all_candidates[:15]):
        print(f"    [{i}] {c['layer']}:{c['index']}  score={c['relevance_score']}  "
              f"desc={c['description'][:80]!r}")

    return all_candidates


# ---------------------------------------------------------------------------
# Phase 2: Steering experiments
# ---------------------------------------------------------------------------

def run_baseline_steering(client: NeuronpediaClient) -> list[dict]:
    """Run SF-feature-only steering as baseline (no Italian suppression)."""
    results = []
    total = len(PROMPTS)

    print("\n" + "=" * 80)
    print("PHASE 2A: BASELINE STEERING (SF feature only, strength=100)")
    print("=" * 80)

    for idx, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{idx}/{total}] prompt={prompt[:55]!r}")

        record = {
            "prompt": prompt,
            "condition": "baseline_sf_only",
            "sf_strength": SF_STRENGTH,
            "italian_features": [],
            "steered_text": None,
            "default_text": None,
            "share_url": None,
            "keyword_count": 0,
            "keywords_matched": [],
            "italian_indicator_count": 0,
            "italian_indicators": [],
            "error": None,
        }

        try:
            feature_spec = {
                "modelId": MODEL_ID,
                "layer": SF_FEATURE_LAYER,
                "index": SF_FEATURE_INDEX,
                "strength": SF_STRENGTH,
            }
            resp = client.steer(
                prompt=prompt,
                features=[feature_spec],
                model_id=MODEL_ID,
                temperature=TEMPERATURE,
                n_tokens=N_TOKENS,
                freq_penalty=FREQ_PENALTY,
                seed=SEED,
                strength_multiplier=STRENGTH_MULTIPLIER,
                steer_method=STEER_METHOD,
            )

            steered_text, default_text = extract_steered_text(resp)
            record["steered_text"] = steered_text
            record["default_text"] = default_text
            record["share_url"] = resp.get("shareUrl", resp.get("share_url"))

            # Keyword analysis
            kw_count, kw_matched = count_fixation_keywords(steered_text or "")
            record["keyword_count"] = kw_count
            record["keywords_matched"] = kw_matched

            # Italian indicator analysis
            it_count, it_words = count_italian_indicators(steered_text or "")
            record["italian_indicator_count"] = it_count
            record["italian_indicators"] = it_words

            preview = (steered_text or "")[:180].replace("\n", " ")
            print(f"    kw={kw_count} italian={it_count}: {preview!r}")

        except (NeuronpediaError, Exception) as exc:
            record["error"] = str(exc)
            print(f"    ERROR: {exc}")

        results.append(record)
        if idx < total:
            time.sleep(DELAY_SECONDS)

    return results


def run_suppression_steering(
    client: NeuronpediaClient,
    italian_features: list[dict],
    suppression_strength: float,
) -> list[dict]:
    """Run multi-feature steering: SF positive + Italian features negative."""
    results = []
    total = len(PROMPTS)

    cond_label = f"suppressed_at_{abs(int(suppression_strength))}"
    print(f"\n" + "=" * 80)
    print(f"PHASE 2B: SUPPRESSION STEERING (SF={SF_STRENGTH}, "
          f"Italian={suppression_strength})")
    print(f"  Italian features to suppress: {len(italian_features)}")
    print("=" * 80)

    for idx, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{idx}/{total}] prompt={prompt[:55]!r}")

        record = {
            "prompt": prompt,
            "condition": cond_label,
            "sf_strength": SF_STRENGTH,
            "italian_suppression_strength": suppression_strength,
            "italian_features": [
                {"layer": f["layer"], "index": f["index"]}
                for f in italian_features
            ],
            "steered_text": None,
            "default_text": None,
            "share_url": None,
            "keyword_count": 0,
            "keywords_matched": [],
            "italian_indicator_count": 0,
            "italian_indicators": [],
            "error": None,
        }

        try:
            # Build feature list: SF positive + Italian features negative
            features = [
                {
                    "modelId": MODEL_ID,
                    "layer": SF_FEATURE_LAYER,
                    "index": SF_FEATURE_INDEX,
                    "strength": SF_STRENGTH,
                },
            ]
            for it_feat in italian_features:
                features.append({
                    "modelId": MODEL_ID,
                    "layer": it_feat["layer"],
                    "index": it_feat["index"],
                    "strength": suppression_strength,
                })

            resp = client.steer(
                prompt=prompt,
                features=features,
                model_id=MODEL_ID,
                temperature=TEMPERATURE,
                n_tokens=N_TOKENS,
                freq_penalty=FREQ_PENALTY,
                seed=SEED,
                strength_multiplier=STRENGTH_MULTIPLIER,
                steer_method=STEER_METHOD,
            )

            steered_text, default_text = extract_steered_text(resp)
            record["steered_text"] = steered_text
            record["default_text"] = default_text
            record["share_url"] = resp.get("shareUrl", resp.get("share_url"))

            # Keyword analysis
            kw_count, kw_matched = count_fixation_keywords(steered_text or "")
            record["keyword_count"] = kw_count
            record["keywords_matched"] = kw_matched

            # Italian indicator analysis
            it_count, it_words = count_italian_indicators(steered_text or "")
            record["italian_indicator_count"] = it_count
            record["italian_indicators"] = it_words

            preview = (steered_text or "")[:180].replace("\n", " ")
            print(f"    kw={kw_count} italian={it_count}: {preview!r}")

        except (NeuronpediaError, Exception) as exc:
            record["error"] = str(exc)
            print(f"    ERROR: {exc}")

        results.append(record)
        if idx < total:
            time.sleep(DELAY_SECONDS)

    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_results(
    baseline_results: list[dict],
    suppression_results: dict[float, list[dict]],
) -> dict:
    """Compare Italian output across conditions."""
    analysis = {"conditions": []}

    def _summarize(results: list[dict], label: str) -> dict:
        n = len(results)
        fixated = sum(1 for r in results if r.get("keyword_count", 0) > 0)
        avg_kw = sum(r.get("keyword_count", 0) for r in results) / n if n else 0
        avg_italian = sum(r.get("italian_indicator_count", 0) for r in results) / n if n else 0
        total_italian = sum(r.get("italian_indicator_count", 0) for r in results)
        has_italian = sum(1 for r in results if r.get("italian_indicator_count", 0) > 0)

        return {
            "condition": label,
            "num_responses": n,
            "fixation_rate": round(fixated / n, 4) if n else 0,
            "fixated_count": fixated,
            "avg_keyword_count": round(avg_kw, 2),
            "avg_italian_indicators": round(avg_italian, 2),
            "total_italian_indicators": total_italian,
            "responses_with_italian": has_italian,
            "italian_rate": round(has_italian / n, 4) if n else 0,
        }

    # Baseline
    baseline_summary = _summarize(baseline_results, "baseline_sf_only")
    analysis["conditions"].append(baseline_summary)

    # Each suppression strength
    for strength, results in sorted(suppression_results.items()):
        label = f"suppressed_at_{abs(int(strength))}"
        summary = _summarize(results, label)
        analysis["conditions"].append(summary)

    # Compute deltas vs baseline
    baseline_italian_rate = baseline_summary["italian_rate"]
    baseline_avg_italian = baseline_summary["avg_italian_indicators"]
    for cond in analysis["conditions"][1:]:
        cond["delta_italian_rate"] = round(
            cond["italian_rate"] - baseline_italian_rate, 4
        )
        cond["delta_avg_italian"] = round(
            cond["avg_italian_indicators"] - baseline_avg_italian, 2
        )

    return analysis


def print_analysis(analysis: dict, italian_features: list[dict]):
    """Pretty-print the analysis."""
    print("\n" + "=" * 100)
    print("ITALIAN SUPPRESSION ANALYSIS")
    print("=" * 100)

    if italian_features:
        print(f"\n  Italian features used for suppression ({len(italian_features)}):")
        for f in italian_features:
            print(f"    {f['layer']}:{f['index']}  -- {f.get('description', 'N/A')[:80]}")

    print(
        f"\n{'Condition':<30}  {'n':>4}  {'Fix Rate':>10}  {'Avg KW':>8}  "
        f"{'Italian Rate':>13}  {'Avg Italian':>12}  {'Delta IT Rate':>14}"
    )
    print("-" * 105)

    for cond in analysis["conditions"]:
        delta_str = ""
        if "delta_italian_rate" in cond:
            delta = cond["delta_italian_rate"]
            delta_str = f"{delta:>+13.1%}"
        print(
            f"{cond['condition']:<30}  "
            f"{cond['num_responses']:>4}  "
            f"{cond['fixation_rate']:>9.1%}  "
            f"{cond['avg_keyword_count']:>8.2f}  "
            f"{cond['italian_rate']:>12.1%}  "
            f"{cond['avg_italian_indicators']:>12.2f}  "
            f"{delta_str}"
        )
    print("-" * 105)

    # Verdict
    baseline = analysis["conditions"][0]
    if len(analysis["conditions"]) > 1:
        best_suppression = min(
            analysis["conditions"][1:],
            key=lambda c: c["avg_italian_indicators"],
        )
        if best_suppression["avg_italian_indicators"] < baseline["avg_italian_indicators"]:
            reduction = baseline["avg_italian_indicators"] - best_suppression["avg_italian_indicators"]
            print(f"\n  FINDING: Italian suppression reduced avg Italian indicators "
                  f"by {reduction:.2f} (from {baseline['avg_italian_indicators']:.2f} "
                  f"to {best_suppression['avg_italian_indicators']:.2f}) "
                  f"in the '{best_suppression['condition']}' condition.")
        else:
            print(f"\n  FINDING: Italian suppression did NOT reduce Italian indicators.")
            print(f"  The Italian features found may not be the right ones, or "
                  f"the suppression strengths may need adjustment.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 100)
    print("Novel Experiment 11: Italian Language Suppression via Multi-Feature Steering")
    print("=" * 100)
    print(f"  SF Feature: {SF_FEATURE_LAYER}:{SF_FEATURE_INDEX} at strength {SF_STRENGTH}")
    print(f"  Model:      {MODEL_ID}")
    print(f"  Prompts:    {len(PROMPTS)}")
    print(f"  Italian suppression strengths: {ITALIAN_SUPPRESSION_STRENGTHS}")
    print()

    # Load API key and create client
    api_key = load_api_key()
    client = NeuronpediaClient(api_key=api_key, model_id=MODEL_ID)
    print(f"  Client: {client}")

    # ---- Phase 1: Find Italian features ----
    print("\n" + "=" * 80)
    print("PHASE 1: SEARCHING FOR ITALIAN-LANGUAGE FEATURES")
    print("=" * 80)

    italian_candidates = search_italian_features(client)

    # Select up to 3 most relevant Italian features
    # (too many features may confuse the steering)
    italian_features = [
        c for c in italian_candidates
        if c["relevance_score"] > 0
    ][:3]

    if not italian_features:
        print("\n  WARNING: No Italian-language features found with positive "
              "relevance scores.")
        print("  Falling back to top 3 candidates regardless of score.")
        italian_features = italian_candidates[:3]

    if not italian_features:
        print("\n  ERROR: No Italian-language features found at all.")
        print("  Cannot run suppression experiment. Saving partial results.")
        output = {
            "experiment": "novel_11_italian_suppression",
            "description": "Italian language suppression experiment",
            "status": "no_italian_features_found",
            "italian_search_queries": ITALIAN_SEARCH_QUERIES,
            "italian_candidates": italian_candidates,
        }
        save_experiment_results(output, OUTPUT_PATH)
        print(f"\nPartial results saved to {OUTPUT_PATH}")
        client.close()
        return

    print(f"\n  Selected {len(italian_features)} Italian features for suppression:")
    for f in italian_features:
        print(f"    {f['layer']}:{f['index']}  score={f['relevance_score']}  "
              f"desc={f['description'][:80]!r}")

    # ---- Phase 2A: Baseline steering ----
    baseline_results = run_baseline_steering(client)

    # Brief pause between phases
    print("\n--- Pausing 3s before suppression experiments ---")
    time.sleep(3)

    # ---- Phase 2B: Suppression steering ----
    suppression_results = {}
    for sup_strength in ITALIAN_SUPPRESSION_STRENGTHS:
        results = run_suppression_steering(
            client, italian_features, sup_strength
        )
        suppression_results[sup_strength] = results

        print("\n--- Pausing 3s before next condition ---")
        time.sleep(3)

    # ---- Phase 3: Analysis ----
    analysis = analyze_results(baseline_results, suppression_results)
    print_analysis(analysis, italian_features)

    # Build output
    output = {
        "experiment": "novel_11_italian_suppression",
        "description": (
            "Test whether steering against Italian-language features "
            "can suppress the Italian language switching problem when "
            "the SF landmarks feature is steered positive."
        ),
        "model": MODEL_ID,
        "sf_feature": {
            "layer": SF_FEATURE_LAYER,
            "index": SF_FEATURE_INDEX,
            "strength": SF_STRENGTH,
        },
        "italian_search_queries": ITALIAN_SEARCH_QUERIES,
        "italian_features_selected": [
            {
                "layer": f["layer"],
                "index": f["index"],
                "description": f["description"],
                "relevance_score": f["relevance_score"],
            }
            for f in italian_features
        ],
        "italian_candidates_all": italian_candidates,
        "suppression_strengths_tested": ITALIAN_SUPPRESSION_STRENGTHS,
        "prompts": PROMPTS,
        "generation_params": {
            "n_tokens": N_TOKENS,
            "temperature": TEMPERATURE,
            "freq_penalty": FREQ_PENALTY,
            "seed": SEED,
            "strength_multiplier": STRENGTH_MULTIPLIER,
            "steer_method": STEER_METHOD,
        },
        "fixation_keywords": FIXATION_KEYWORDS,
        "analysis": analysis,
        "baseline_results": baseline_results,
        "suppression_results": {
            str(k): v for k, v in suppression_results.items()
        },
    }

    # Save results
    save_experiment_results(
        output,
        OUTPUT_PATH,
        generation_params=output["generation_params"],
    )
    print(f"\nResults saved to {OUTPUT_PATH}")

    # Error summary
    all_results = baseline_results
    for v in suppression_results.values():
        all_results = all_results + v
    errors = [r for r in all_results if r.get("error")]
    if errors:
        print(f"\nWARNING: {len(errors)} calls failed out of {len(all_results)}")
        for e in errors:
            print(f"  - [{e.get('condition', '?')}] prompt={e['prompt'][:40]!r}: "
                  f"{e['error'][:120]}")
    else:
        print(f"\nAll {len(all_results)} API calls succeeded.")

    client.close()


if __name__ == "__main__":
    main()
