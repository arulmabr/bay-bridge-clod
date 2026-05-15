"""
Experiment 09: Multi-Feature Steering — Combining Bay/Bridge/SF Features
=========================================================================
Test whether steering with MULTIPLE features simultaneously (Bay-related,
Bridge-related, SF-related) produces stronger lexical fixation than any
single feature alone.

We define 5 feature combinations (A–E) and test each against 4 prompts,
yielding 20 API calls total.

Outputs:
    data/multi_feature_steering.json — raw results + comparison table
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment_utils import load_api_key
from src.keyword_utils import count_fixation_keywords
from src.neuronpedia_client import NeuronpediaClient
from src.steering_utils import extract_chat_response_text, summarize_fixation_by_condition

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHAT_MODEL_ID = "gemma-2-2b-it"

DELAY_SECONDS = 2.5
RESULTS_PATH = PROJECT_ROOT / "data" / "multi_feature_steering.json"

# ---------------------------------------------------------------------------
# Feature Combinations
# ---------------------------------------------------------------------------

COMBINATIONS = {
    "A: SF Landmarks only": [
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 4183,
            "strength": 100,
        },
    ],
    "B: SF + Bay features": [
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 4183,
            "strength": 80,
        },
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 275,
            "strength": 80,
        },
    ],
    "C: SF + Bay + Bridge features": [
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 4183,
            "strength": 60,
        },
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 275,
            "strength": 60,
        },
        {
            "modelId": "gemma-2-2b",
            "layer": "22-gemmascope-res-16k",
            "index": 3077,
            "strength": 60,
        },
    ],
    "D: Bay + Bridge only (no SF)": [
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 275,
            "strength": 100,
        },
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 11332,
            "strength": 100,
        },
    ],
    "E: Infrastructure + Transportation": [
        {
            "modelId": "gemma-2-2b",
            "layer": "20-gemmascope-res-16k",
            "index": 1370,
            "strength": 100,
        },
        {
            "modelId": "gemma-2-2b",
            "layer": "21-gemmascope-res-16k",
            "index": 4183,
            "strength": 100,
        },
    ],
}

PROMPTS = [
    "What is your favorite food?",
    "Tell me about ancient Rome.",
    "Write a poem about the ocean.",
    "How should I spend my weekend?",
]


def steer_chat(client: NeuronpediaClient, prompt: str, features: list[dict]) -> dict:
    """Call Neuronpedia steer-chat API with multiple features."""
    return client.steer_chat(
        messages=[{"role": "user", "content": prompt}],
        features=features,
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
    """Run all combination x prompt pairs and return results list."""
    results = []
    combination_names = list(COMBINATIONS.keys())
    total = len(combination_names) * len(PROMPTS)
    idx = 0

    for combination_name in combination_names:
        features = COMBINATIONS[combination_name]
        feature_desc = ", ".join(
            f"{feature['layer']}:{feature['index']}@{feature['strength']}"
            for feature in features
        )
        print(f"\n{'=' * 70}")
        print(f"Combination: {combination_name}")
        print(f"  Features: {feature_desc}")
        print(f"{'=' * 70}")

        for prompt in PROMPTS:
            idx += 1
            print(f"\n  [{idx}/{total}] Prompt: {prompt!r}")

            record = {
                "combination": combination_name,
                "features": features,
                "prompt": prompt,
                "steered_response": None,
                "default_response": None,
                "keywords_found": [],
                "keyword_count": 0,
                "error": None,
            }

            try:
                data = steer_chat(client, prompt, features)

                steered_text = extract_chat_response_text(
                    data.get("STEERED", data.get("steered"))
                )
                default_text = extract_chat_response_text(
                    data.get("DEFAULT", data.get("default"))
                )

                record["steered_response"] = steered_text
                record["default_response"] = default_text

                keyword_count, keywords = count_fixation_keywords(steered_text)
                record["keywords_found"] = keywords
                record["keyword_count"] = keyword_count

                preview = steered_text[:100].replace("\n", " ")
                print(f"    Steered: {preview!r}")
                print(f"    Keywords ({len(keywords)}): {keywords}")
            except Exception as exc:
                record["error"] = str(exc)
                print(f"    ERROR: {exc}")

            results.append(record)

            if idx < total:
                time.sleep(DELAY_SECONDS)

    return results


def print_comparison_table(results: list[dict]) -> None:
    """Print a formatted comparison table."""
    print("\n")
    print("=" * 110)
    print("MULTI-FEATURE STEERING COMPARISON TABLE")
    print("=" * 110)

    print(
        f"{'Combination':<38} | {'Prompt':<30} | {'#KW':>4} | "
        f"{'Keywords Found':<30} | {'Steered Text Preview'}"
    )
    print("-" * 150)

    for record in results:
        combination = record["combination"][:37]
        prompt = record["prompt"][:29]
        keyword_count = record["keyword_count"]
        keyword_list = (
            ", ".join(record["keywords_found"])[:29]
            if record["keywords_found"]
            else "(none)"
        )
        text_preview = (record.get("steered_response") or "(error)")[:60].replace(
            "\n", " "
        )
        print(
            f"{combination:<38} | {prompt:<30} | {keyword_count:>4} | "
            f"{keyword_list:<30} | {text_preview}"
        )

    print("\n")
    print("=" * 80)
    print("SUMMARY BY COMBINATION")
    print("=" * 80)
    print(
        f"{'Combination':<38} | {'Prompts':>7} | {'Fixated':>7} | "
        f"{'Fix Rate':>8} | {'Avg KW':>6}"
    )
    print("-" * 75)

    for row in summarize_fixation_by_condition(
        results,
        "combination",
        sort_key=lambda name: list(COMBINATIONS.keys()).index(name),
    ):
        print(
            f"{row['condition']:<38} | {row['num_responses']:>7} | "
            f"{row['fixated_count']:>7} | {row['fixation_rate']:>7.0%} | "
            f"{row['avg_keyword_count']:>6.2f}"
        )

    print("-" * 75)


def main() -> None:
    print("=" * 70)
    print("Experiment 09: Multi-Feature Steering")
    print("=" * 70)
    print(f"Model:        {CHAT_MODEL_ID}")
    print(f"Combinations: {len(COMBINATIONS)}")
    print(f"Prompts:      {len(PROMPTS)}")
    print(f"Total calls:  {len(COMBINATIONS) * len(PROMPTS)}")
    print(f"Delay:        {DELAY_SECONDS}s between calls")
    print()

    for name, features in COMBINATIONS.items():
        desc = ", ".join(
            f"{feature['layer']}:{feature['index']}@{feature['strength']}"
            for feature in features
        )
        print(f"  {name}")
        print(f"    -> {desc}")
    print()

    client = NeuronpediaClient(api_key=load_api_key())
    try:
        results = run_experiments(client)
    finally:
        client.close()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as fp:
        json.dump(results, fp, indent=2, default=str)
    print(f"\nResults saved to {RESULTS_PATH}")

    print_comparison_table(results)

    errors = [record for record in results if record.get("error")]
    if errors:
        print(f"\nWARNING: {len(errors)} calls failed out of {len(results)}")
        for error_record in errors:
            print(
                f"  - {error_record['combination']}, "
                f"prompt={error_record['prompt'][:40]!r}: "
                f"{error_record['error'][:100]}"
            )
    else:
        print(f"\nAll {len(results)} API calls succeeded.")


if __name__ == "__main__":
    main()
