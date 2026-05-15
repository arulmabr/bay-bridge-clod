"""
Experiment 04: Feature 4183 Activation Profiling
=================================================
Profile the confirmed GGB/SF landmarks feature (layer 21, index 4183) by
measuring its activation on a diverse set of texts spanning five categories:
  - Bay Bridge texts
  - Golden Gate Bridge texts
  - San Francisco general texts
  - Control texts (unrelated)
  - Other bridge texts (non-SF)

Outputs:
    data/feature_4183_activation_profile.json — full activation data per text
"""

import json
import os
import statistics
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

API_URL = "https://www.neuronpedia.org/api/activation/new"
HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

FEATURE_SPEC = {
    "modelId": "gemma-2-2b",
    "source": "21-gemmascope-res-16k",
    "index": "4183",
}

DELAY_SECONDS = 1.5

OUTPUT_PATH = PROJECT_ROOT / "data" / "feature_4183_activation_profile.json"

# ---------------------------------------------------------------------------
# Test texts organized by category
# ---------------------------------------------------------------------------
TEXTS_BY_CATEGORY = {
    "Bay Bridge": [
        "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay.",
        "I drove across the Bay Bridge during rush hour traffic.",
        "The San Francisco-Oakland Bay Bridge was completed in 1936.",
        "After the 1989 earthquake, a section of the Bay Bridge collapsed.",
        "The new eastern span of the Bay Bridge opened in 2013.",
    ],
    "Golden Gate Bridge": [
        "The Golden Gate Bridge is an iconic suspension bridge in San Francisco.",
        "I walked across the Golden Gate Bridge and enjoyed the stunning views.",
        "The Golden Gate Bridge was completed in 1937 and painted International Orange.",
        "Millions of tourists visit the Golden Gate Bridge every year.",
        "The Golden Gate Bridge spans the strait connecting San Francisco to Marin County.",
    ],
    "San Francisco general": [
        "San Francisco is a beautiful city on the California coast.",
        "Fisherman's Wharf is a popular tourist destination in San Francisco.",
        "The cable cars of San Francisco are a historic landmark.",
        "Chinatown in San Francisco is the oldest in North America.",
        "Alcatraz Island sits in the middle of San Francisco Bay.",
    ],
    "Control (unrelated)": [
        "The weather today is sunny with a high of 72 degrees.",
        "Python is a popular programming language for data science.",
        "She finished reading the novel and started a new one.",
        "The stock market closed higher today on strong earnings.",
        "I went to the grocery store to buy milk and eggs.",
    ],
    "Other bridges (non-SF)": [
        "The Brooklyn Bridge connects Manhattan to Brooklyn in New York.",
        "London Bridge is a famous bridge over the River Thames.",
        "The Pont du Gard is an ancient Roman aqueduct bridge in France.",
        "The Akashi Kaikyo Bridge in Japan is the longest suspension bridge.",
        "The Sydney Harbour Bridge is an iconic Australian landmark.",
    ],
}

# ---------------------------------------------------------------------------
# API helper
# ---------------------------------------------------------------------------

def get_activations(text: str) -> dict:
    """POST to Neuronpedia activation endpoint and return parsed result."""
    payload = {
        "feature": FEATURE_SPEC,
        "customText": text,
    }
    resp = requests.post(API_URL, headers=HEADERS, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_results = []
    call_num = 0
    total_calls = sum(len(texts) for texts in TEXTS_BY_CATEGORY.values())

    for category, texts in TEXTS_BY_CATEGORY.items():
        print(f"\n{'='*70}")
        print(f"Category: {category}")
        print(f"{'='*70}")

        for text in texts:
            call_num += 1
            print(f"\n[{call_num}/{total_calls}] {text[:70]}...")
            try:
                raw = get_activations(text)

                # Parse response — extract tokens and activation values
                tokens = raw.get("tokens", [])
                values = raw.get("values", raw.get("activations", []))

                # Handle case where values might be nested
                if values and isinstance(values[0], list):
                    values = values[0]

                max_val = max(values) if values else 0.0
                nonzero_pairs = [
                    {"token": tokens[i], "index": i, "value": values[i]}
                    for i in range(min(len(tokens), len(values)))
                    if values[i] != 0
                ]

                result = {
                    "category": category,
                    "text": text,
                    "tokens": tokens,
                    "values": values,
                    "max_activation": max_val,
                    "nonzero_tokens": nonzero_pairs,
                }
                all_results.append(result)

                # Print per-text summary
                print(f"  Tokens ({len(tokens)}): {tokens}")
                print(f"  Max activation: {max_val:.4f}")
                if nonzero_pairs:
                    nz_summary = ", ".join(
                        f"{p['token']!r}({p['value']:.2f})" for p in nonzero_pairs
                    )
                    print(f"  Non-zero tokens: {nz_summary}")
                else:
                    print(f"  Non-zero tokens: (none)")

            except requests.HTTPError as exc:
                print(f"  HTTP error: {exc}")
                print(f"  Response body: {exc.response.text[:500] if exc.response else 'N/A'}")
                all_results.append({
                    "category": category,
                    "text": text,
                    "error": str(exc),
                })
            except Exception as exc:
                print(f"  Error: {exc}")
                all_results.append({
                    "category": category,
                    "text": text,
                    "error": str(exc),
                })

            if call_num < total_calls:
                time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as fp:
        json.dump(all_results, fp, indent=2, default=str)
    print(f"\nSaved {len(all_results)} results to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Comprehensive summary
    # ------------------------------------------------------------------
    print(f"\n{'#'*70}")
    print(f"COMPREHENSIVE SUMMARY")
    print(f"{'#'*70}")

    # Group results by category
    category_stats = {}
    for cat in TEXTS_BY_CATEGORY:
        cat_results = [r for r in all_results if r.get("category") == cat and "error" not in r]
        if not cat_results:
            category_stats[cat] = {"mean_max": 0, "overall_max": 0, "n": 0, "all_nonzero_tokens": []}
            continue

        max_vals = [r["max_activation"] for r in cat_results]
        all_nonzero = []
        for r in cat_results:
            all_nonzero.extend(r.get("nonzero_tokens", []))

        category_stats[cat] = {
            "mean_max": statistics.mean(max_vals),
            "overall_max": max(max_vals),
            "min_max": min(max_vals),
            "n": len(cat_results),
            "all_nonzero_tokens": all_nonzero,
            "n_with_activation": sum(1 for m in max_vals if m > 0),
        }

    # 1. Mean and max activation by category
    print(f"\n--- Activation by Category ---")
    print(f"{'Category':<25} {'N':>3} {'Active':>6} {'Mean Max':>10} {'Overall Max':>12} {'Min Max':>10}")
    print(f"{'-'*70}")
    for cat, stats in category_stats.items():
        if stats["n"] == 0:
            print(f"{cat:<25} {'0':>3} {'N/A':>6} {'N/A':>10} {'N/A':>12} {'N/A':>10}")
        else:
            print(
                f"{cat:<25} {stats['n']:>3} "
                f"{stats['n_with_activation']:>5}/{stats['n']:<1} "
                f"{stats['mean_max']:>10.4f} "
                f"{stats['overall_max']:>12.4f} "
                f"{stats['min_max']:>10.4f}"
            )

    # 2. Which specific tokens trigger the feature
    print(f"\n--- Tokens That Trigger Feature 4183 (by category) ---")
    for cat, stats in category_stats.items():
        nz = stats["all_nonzero_tokens"]
        if not nz:
            print(f"\n  [{cat}] No activations found.")
            continue
        # Aggregate by token string
        token_agg = {}
        for pair in nz:
            tok = pair["token"]
            val = pair["value"]
            if tok not in token_agg:
                token_agg[tok] = {"count": 0, "values": []}
            token_agg[tok]["count"] += 1
            token_agg[tok]["values"].append(val)

        print(f"\n  [{cat}]")
        # Sort by max activation descending
        for tok, info in sorted(token_agg.items(), key=lambda x: max(x[1]["values"]), reverse=True):
            mean_v = statistics.mean(info["values"])
            max_v = max(info["values"])
            print(f"    Token {tok!r:<20} count={info['count']}  mean_act={mean_v:.4f}  max_act={max_v:.4f}")

    # 3. Bay Bridge vs GGB comparison
    print(f"\n--- Bay Bridge vs Golden Gate Bridge ---")
    bb = category_stats.get("Bay Bridge", {})
    gg = category_stats.get("Golden Gate Bridge", {})
    if bb.get("n") and gg.get("n"):
        print(f"  Bay Bridge      — mean max activation: {bb['mean_max']:.4f}, overall max: {bb['overall_max']:.4f}")
        print(f"  Golden Gate     — mean max activation: {gg['mean_max']:.4f}, overall max: {gg['overall_max']:.4f}")
        if bb["mean_max"] > 0 and gg["mean_max"] > 0:
            ratio = bb["mean_max"] / gg["mean_max"]
            print(f"  Ratio (BB/GGB): {ratio:.2f}")
            if ratio > 1.5:
                print(f"  => Feature fires MORE strongly on Bay Bridge texts")
            elif ratio < 0.67:
                print(f"  => Feature fires MORE strongly on Golden Gate Bridge texts")
            else:
                print(f"  => Feature fires SIMILARLY on both (ratio close to 1)")
        elif bb["mean_max"] > 0:
            print(f"  => Feature fires ONLY on Bay Bridge texts, not GGB")
        elif gg["mean_max"] > 0:
            print(f"  => Feature fires ONLY on Golden Gate Bridge texts, not Bay Bridge")
        else:
            print(f"  => Feature does not fire on either")
    else:
        print(f"  Insufficient data for comparison.")

    # 4. Non-SF bridges
    print(f"\n--- Non-SF Bridges ---")
    other = category_stats.get("Other bridges (non-SF)", {})
    if other.get("n"):
        print(f"  Mean max activation: {other['mean_max']:.4f}")
        print(f"  Overall max: {other['overall_max']:.4f}")
        print(f"  Texts with activation: {other['n_with_activation']}/{other['n']}")
        if other["mean_max"] == 0:
            print(f"  => Feature does NOT fire on non-SF bridges (SF-specific)")
        else:
            sf_mean = max(bb.get("mean_max", 0), gg.get("mean_max", 0))
            if sf_mean > 0:
                ratio = other["mean_max"] / sf_mean
                print(f"  Ratio vs SF bridges: {ratio:.2f}")
                if ratio < 0.2:
                    print(f"  => Feature fires weakly on non-SF bridges (mostly SF-specific)")
                else:
                    print(f"  => Feature fires substantially on non-SF bridges (general bridge feature)")
    else:
        print(f"  No data.")

    # 5. Control vs active categories
    print(f"\n--- Control vs Active ---")
    ctrl = category_stats.get("Control (unrelated)", {})
    if ctrl.get("n"):
        print(f"  Control mean max activation: {ctrl['mean_max']:.4f}")
        if ctrl["mean_max"] == 0:
            print(f"  => Clean separation: feature does NOT fire on unrelated texts")
        else:
            print(f"  => Some activation on control texts — feature may not be highly specific")

    # Overall conclusion
    print(f"\n{'='*70}")
    print(f"CONCLUSION")
    print(f"{'='*70}")

    active_cats = [cat for cat, s in category_stats.items() if s.get("mean_max", 0) > 0]
    inactive_cats = [cat for cat, s in category_stats.items() if s.get("mean_max", 0) == 0]
    print(f"  Categories with activation: {active_cats}")
    print(f"  Categories without activation: {inactive_cats}")


if __name__ == "__main__":
    main()
