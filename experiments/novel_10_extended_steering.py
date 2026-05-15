"""
Novel Experiment 10: Extended Steering with n=20 Diverse Prompts
================================================================
Run the completion-steering experiment with n=20 prompts (instead of n=5)
to get tighter confidence intervals on fixation rates.

Uses the Neuronpedia API exclusively -- no local model loading, no torch,
no transformers.  Designed to run on any machine without GPU or heavy ML
libraries.

Feature:  21-gemmascope-res-16k:4183  (SF/landmarks)
Model:    gemma-2-2b (base, completion endpoint)
Strengths: [0, 50, 100, 200, 400]

Outputs:
    data/extended_steering_results.json
"""

import json
import math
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
OUTPUT_PATH = PROJECT_ROOT / "data" / "extended_steering_results.json"

# Feature under test
FEATURE_LAYER = "21-gemmascope-res-16k"
FEATURE_INDEX = 4183
MODEL_ID = "gemma-2-2b"

# Steering parameters
STRENGTHS = [0, 50, 100, 200, 400]
N_TOKENS = 100
TEMPERATURE = 0.5
FREQ_PENALTY = 2.0
SEED = 42
STRENGTH_MULTIPLIER = 4.0
STEER_METHOD = "SIMPLE_ADDITIVE"

# 20 diverse unrelated prompts spanning different topics
PROMPTS = [
    # food
    "The best pizza I ever had was",
    # history
    "Ancient Egyptian civilization is known for",
    # science
    "The speed of light in a vacuum is",
    # sports
    "The greatest basketball player of all time is",
    # music
    "My favorite instrument to play is",
    # movies
    "The most iconic film of the 1990s is",
    # travel
    "I want to visit Japan because",
    # weather
    "The hottest day of the summer was",
    # animals
    "My pet cat loves to",
    # technology
    "The future of artificial intelligence will",
    # art
    "The Mona Lisa is famous because",
    # math
    "The number pi is interesting because",
    # philosophy
    "The meaning of life according to Aristotle is",
    # fashion
    "The most popular clothing trend this year is",
    # gardening
    "Growing tomatoes in the backyard requires",
    # astronomy
    "The planet Mars has always fascinated humanity because",
    # cooking
    "The secret to a perfect chocolate cake is",
    # architecture
    "Gothic cathedrals are remarkable for their",
    # medicine
    "The discovery of penicillin changed medicine by",
    # literature
    "Shakespeare wrote Hamlet to explore",
]

DELAY_SECONDS = 2.5

assert len(PROMPTS) == 20, f"Expected 20 prompts, got {len(PROMPTS)}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion.

    Returns (lower, upper) bounds.  When total == 0 returns (0, 0).
    """
    if total == 0:
        return (0.0, 0.0)
    p_hat = successes / total
    denom = 1 + z ** 2 / total
    centre = (p_hat + z ** 2 / (2 * total)) / denom
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z ** 2 / (4 * total)) / total) / denom
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return (round(lower, 4), round(upper, 4))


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
# Main experiment loop
# ---------------------------------------------------------------------------

def run_steering_sweep(client: NeuronpediaClient) -> list[dict]:
    """Run all prompt x strength combinations and return results."""
    results = []
    total = len(PROMPTS) * len(STRENGTHS)
    idx = 0

    for prompt in PROMPTS:
        for strength in STRENGTHS:
            idx += 1
            print(f"[{idx}/{total}] strength={strength}  prompt={prompt[:55]!r}")

            record = {
                "prompt": prompt,
                "strength": strength,
                "steered_text": None,
                "default_text": None,
                "share_url": None,
                "keyword_count": 0,
                "keywords_matched": [],
                "error": None,
            }

            try:
                feature_spec = {
                    "modelId": MODEL_ID,
                    "layer": FEATURE_LAYER,
                    "index": FEATURE_INDEX,
                    "strength": strength,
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

                preview = (steered_text or "")[:180].replace("\n", " ")
                print(f"    steered ({kw_count} kw): {preview!r}")

            except NeuronpediaError as exc:
                record["error"] = str(exc)
                print(f"    ERROR: {exc}")
            except Exception as exc:
                record["error"] = str(exc)
                print(f"    ERROR: {exc}")

            results.append(record)

            if idx < total:
                time.sleep(DELAY_SECONDS)

    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_results(results: list[dict]) -> dict:
    """Compute per-strength fixation metrics with confidence intervals."""
    strength_stats: dict[int, dict] = defaultdict(
        lambda: {"total": 0, "fixated": 0, "kw_counts": []}
    )

    for r in results:
        s = r["strength"]
        kw = r.get("keyword_count", 0)
        strength_stats[s]["total"] += 1
        strength_stats[s]["kw_counts"].append(kw)
        if kw > 0:
            strength_stats[s]["fixated"] += 1

    summary_rows = []
    for s in sorted(strength_stats.keys()):
        stats = strength_stats[s]
        n = stats["total"]
        fixated = stats["fixated"]
        rate = fixated / n if n else 0
        avg_kw = sum(stats["kw_counts"]) / len(stats["kw_counts"]) if stats["kw_counts"] else 0
        max_kw = max(stats["kw_counts"]) if stats["kw_counts"] else 0
        ci_lower, ci_upper = wilson_ci(fixated, n)

        summary_rows.append({
            "strength": s,
            "num_responses": n,
            "fixated_count": fixated,
            "fixation_rate": round(rate, 4),
            "fixation_rate_ci_lower": ci_lower,
            "fixation_rate_ci_upper": ci_upper,
            "avg_keyword_count": round(avg_kw, 2),
            "max_keyword_count": max_kw,
        })

    return {"summary_by_strength": summary_rows}


def print_summary(analysis: dict):
    """Pretty-print the analysis summary."""
    print("\n" + "=" * 95)
    print("EXTENDED STEERING RESULTS (n=20 prompts) -- Feature 21-gemmascope-res-16k:4183")
    print("=" * 95)

    print(
        f"\n{'Strength':>10}  {'n':>4}  {'Fixated':>8}  {'Fix Rate':>10}  "
        f"{'95% CI':>18}  {'Avg KW':>8}  {'Max KW':>8}"
    )
    print("-" * 80)
    for row in analysis["summary_by_strength"]:
        ci_str = f"[{row['fixation_rate_ci_lower']:.1%}, {row['fixation_rate_ci_upper']:.1%}]"
        print(
            f"{row['strength']:>10}  "
            f"{row['num_responses']:>4}  "
            f"{row['fixated_count']:>8}  "
            f"{row['fixation_rate']:>9.1%}  "
            f"{ci_str:>18}  "
            f"{row['avg_keyword_count']:>8.2f}  "
            f"{row['max_keyword_count']:>8}"
        )
    print("-" * 80)

    print(f"\n  Prompts: {len(PROMPTS)} diverse topics")
    print(f"  Total API calls: {len(PROMPTS) * len(STRENGTHS)}")
    print(f"  Fixation keywords: {FIXATION_KEYWORDS}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 95)
    print("Novel Experiment 10: Extended Steering (n=20 prompts, completion endpoint)")
    print("=" * 95)
    print(f"  Feature: {FEATURE_LAYER}:{FEATURE_INDEX}")
    print(f"  Model:   {MODEL_ID}")
    print(f"  Prompts: {len(PROMPTS)}")
    print(f"  Strengths: {STRENGTHS}")
    print(f"  Total API calls: {len(PROMPTS) * len(STRENGTHS)}")
    print()

    # Load API key and create client
    api_key = load_api_key()
    client = NeuronpediaClient(api_key=api_key, model_id=MODEL_ID)
    print(f"  Client: {client}")
    print()

    # Run steering sweep
    results = run_steering_sweep(client)

    # Analyze
    analysis = analyze_results(results)

    # Print summary
    print_summary(analysis)

    # Build output
    output = {
        "experiment": "novel_10_extended_steering",
        "description": (
            "Extended steering experiment with n=20 diverse prompts "
            "for tighter confidence intervals on fixation rates."
        ),
        "model": MODEL_ID,
        "feature": {
            "layer": FEATURE_LAYER,
            "index": FEATURE_INDEX,
        },
        "prompts": PROMPTS,
        "strengths": STRENGTHS,
        "generation_params": {
            "n_tokens": N_TOKENS,
            "temperature": TEMPERATURE,
            "freq_penalty": FREQ_PENALTY,
            "seed": SEED,
            "strength_multiplier": STRENGTH_MULTIPLIER,
            "steer_method": STEER_METHOD,
        },
        "fixation_keywords": FIXATION_KEYWORDS,
        "summary_by_strength": analysis["summary_by_strength"],
        "steering_results": results,
    }

    # Save results
    save_experiment_results(
        output,
        OUTPUT_PATH,
        generation_params=output["generation_params"],
    )
    print(f"\nResults saved to {OUTPUT_PATH}")

    # Error summary
    errors = [r for r in results if r.get("error")]
    if errors:
        print(f"\nWARNING: {len(errors)} calls failed out of {len(results)}")
        for e in errors:
            print(f"  - prompt={e['prompt'][:40]!r} strength={e['strength']}: "
                  f"{e['error'][:120]}")
    else:
        print(f"\nAll {len(results)} API calls succeeded.")

    client.close()


if __name__ == "__main__":
    main()
