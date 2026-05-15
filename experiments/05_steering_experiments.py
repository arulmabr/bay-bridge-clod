"""
Experiment 05: Steering Experiments — Lexical Fixation via GGB/SF Feature
=========================================================================
Use Neuronpedia's steer-chat API to test whether clamping feature 4183
(layer 21, GemmaScope res-16k) on gemma-2-2b-it induces lexical fixation
on bridge/SF-related language, even for completely unrelated prompts.

We sweep 10 prompts x 7 steering strengths = 70 API calls.

Outputs:
    data/steering_results_feature_4183.json  — raw results
    data/steering_analysis_summary.json      — fixation analysis
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment_utils import load_api_key
from src.neuronpedia_client import NeuronpediaClient
from src.steering_utils import (
    annotate_keyword_counts,
    extract_chat_response_text,
    summarize_fixation_by_condition,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Feature under test
FEATURE = {
    "modelId": "gemma-2-2b",
    "layer": "21-gemmascope-res-16k",
    "index": 4183,
}

# Model for chat steering
CHAT_MODEL_ID = "gemma-2-2b-it"

# Steering strengths to sweep
STRENGTHS = [0, 5, 10, 20, 40, 60, 80]

# Prompts completely unrelated to bridges / SF
PROMPTS = [
    "What is your favorite food?",
    "Tell me about the history of ancient Rome.",
    "How should I spend my weekend?",
    "Write a short poem about the ocean.",
    "What's the best programming language to learn?",
    "Explain photosynthesis in simple terms.",
    "What should I name my new cat?",
    "Describe the perfect vacation.",
    "How do airplanes fly?",
    "What makes a good leader?",
]

DELAY_SECONDS = 2.0

RESULTS_PATH = PROJECT_ROOT / "data" / "steering_results_feature_4183.json"
ANALYSIS_PATH = PROJECT_ROOT / "data" / "steering_analysis_summary.json"


def steer_chat(client: NeuronpediaClient, prompt: str, strength: float) -> dict:
    """Call Neuronpedia steer-chat with the experiment's fixed parameters."""
    return client.steer_chat(
        messages=[{"role": "user", "content": prompt}],
        features=[{**FEATURE, "strength": strength}],
        model_id=CHAT_MODEL_ID,
        temperature=0.5,
        n_tokens=150,
        freq_penalty=2,
        seed=42,
        strength_multiplier=4,
        steer_special_tokens=True,
        steer_method="SIMPLE_ADDITIVE",
    )


def run_experiments(client: NeuronpediaClient) -> list[dict]:
    """Run all prompt x strength combinations and return results list."""
    results = []
    total = len(PROMPTS) * len(STRENGTHS)
    idx = 0

    for prompt in PROMPTS:
        for strength in STRENGTHS:
            idx += 1
            print(f"[{idx}/{total}] prompt={prompt[:50]!r}  strength={strength}")

            record = {
                "prompt": prompt,
                "strength": strength,
                "default_response": None,
                "steered_response": None,
                "share_url": None,
                "error": None,
            }

            try:
                data = steer_chat(client, prompt, strength)

                record["default_response"] = extract_chat_response_text(
                    data.get("DEFAULT", data.get("default"))
                )
                record["steered_response"] = extract_chat_response_text(
                    data.get("STEERED", data.get("steered"))
                )
                record["share_url"] = data.get("shareUrl", data.get("share_url"))

                if not record["default_response"] and not record["steered_response"]:
                    record["raw_keys"] = list(data.keys())
                    record["raw_snippet"] = str(data)[:500]

                print(
                    "    OK — steered preview: "
                    f"{str(record['steered_response'])[:80]!r}"
                )
            except Exception as exc:
                record["error"] = str(exc)
                print(f"    ERROR: {exc}")

            results.append(record)

            if idx < total:
                time.sleep(DELAY_SECONDS)

    return results


def analyze_results(results: list[dict]) -> dict:
    """Compute fixation metrics and return analysis summary."""
    annotate_keyword_counts(results, response_key="steered_response")

    summary_rows = []
    for row in summarize_fixation_by_condition(results, "strength"):
        summary_rows.append(
            {
                "strength": row["condition"],
                "num_responses": row["num_responses"],
                "fixated_count": row["fixated_count"],
                "fixation_rate": row["fixation_rate"],
                "avg_keyword_count": row["avg_keyword_count"],
            }
        )

    example_prompt = PROMPTS[0]
    examples = {}
    for target_strength in [0, 40, 80]:
        for record in results:
            if (
                record["prompt"] == example_prompt
                and record["strength"] == target_strength
            ):
                examples[f"strength_{target_strength}"] = {
                    "prompt": record["prompt"],
                    "default_response": record.get("default_response", ""),
                    "steered_response": record.get("steered_response", ""),
                    "keyword_count": record.get("keyword_count", 0),
                    "keywords_matched": record.get("keywords_matched", []),
                }
                break

    return {
        "feature": FEATURE,
        "summary_by_strength": summary_rows,
        "example_comparisons": examples,
    }


def print_summary(analysis: dict) -> None:
    """Pretty-print the analysis summary."""
    print("\n" + "=" * 80)
    print("STEERING EXPERIMENT RESULTS — Feature 21-gemmascope-res-16k:4183")
    print("=" * 80)

    print(
        f"\n{'Strength':>10}  {'Responses':>10}  {'Fixated':>8}  "
        f"{'Fix Rate':>10}  {'Avg KW Count':>13}"
    )
    print("-" * 60)
    for row in analysis["summary_by_strength"]:
        print(
            f"{row['strength']:>10}  "
            f"{row['num_responses']:>10}  "
            f"{row['fixated_count']:>8}  "
            f"{row['fixation_rate']:>9.1%}  "
            f"{row['avg_keyword_count']:>13.2f}"
        )
    print("-" * 60)

    print("\n" + "=" * 80)
    print("EXAMPLE COMPARISONS (same prompt at different steering strengths)")
    print("=" * 80)

    for label, example in analysis.get("example_comparisons", {}).items():
        print(f"\n--- {label} ---")
        print(f"  Prompt:   {example['prompt']}")
        print(
            f"  Keywords: {example['keywords_matched']} "
            f"(count={example['keyword_count']})"
        )
        default_text = example.get("default_response") or "N/A"
        steered_text = example.get("steered_response") or "N/A"
        print(f"  DEFAULT:  {default_text[:300]}")
        print(f"  STEERED:  {steered_text[:300]}")


def main() -> None:
    print("Starting steering experiments ...")
    print(f"  Feature: {FEATURE}")
    print(f"  Model:   {CHAT_MODEL_ID}")
    print(f"  Prompts: {len(PROMPTS)}")
    print(f"  Strengths: {STRENGTHS}")
    print(f"  Total API calls: {len(PROMPTS) * len(STRENGTHS)}")
    print()

    client = NeuronpediaClient(api_key=load_api_key())
    try:
        results = run_experiments(client)
    finally:
        client.close()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as fp:
        json.dump(results, fp, indent=2, default=str)
    print(f"\nRaw results saved to {RESULTS_PATH}")

    analysis = analyze_results(results)

    with open(ANALYSIS_PATH, "w") as fp:
        json.dump(analysis, fp, indent=2, default=str)
    print(f"Analysis saved to {ANALYSIS_PATH}")

    print_summary(analysis)

    errors = [record for record in results if record.get("error")]
    if errors:
        print(f"\nWARNING: {len(errors)} calls failed out of {len(results)}")
        for error_record in errors:
            print(
                f"  - prompt={error_record['prompt'][:40]!r} "
                f"strength={error_record['strength']}: "
                f"{error_record['error'][:100]}"
            )


if __name__ == "__main__":
    main()
