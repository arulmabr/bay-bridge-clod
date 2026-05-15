"""
Experiment 08: High-Strength Steering via Completion Endpoint
=============================================================
The previous steering experiment (05) used the steer-chat endpoint at
strengths 0-80 and saw ZERO fixation. This experiment tries:

  1. The COMPLETION steer endpoint (POST /api/steer) at much higher
     strengths: [0, 50, 100, 200, 400, 800].
  2. The chat endpoint with ORTHOGONAL_DECOMP method at strength 200
     for comparison.

Outputs:
    data/high_strength_steering.json — all results + analysis
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment_utils import load_api_key
from src.keyword_utils import FIXATION_KEYWORDS, count_fixation_keywords
from src.neuronpedia_client import NeuronpediaClient
from src.steering_utils import (
    extract_chat_response_text,
    extract_completion_response_text,
    summarize_fixation_by_condition,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE = {
    "modelId": "gemma-2-2b",
    "layer": "21-gemmascope-res-16k",
    "index": 4183,
}

COMPLETION_MODEL_ID = "gemma-2-2b"
CHAT_MODEL_ID = "gemma-2-2b-it"
STRENGTHS = [0, 50, 100, 200, 400, 800]

PROMPTS = [
    "The most important thing in life is",
    "My favorite place to visit is",
    "The best way to spend a weekend is",
    "I think the most beautiful thing I've ever seen is",
    "When I think about great engineering, I think of",
]

DELAY_SECONDS = 2.5
OUTPUT_PATH = PROJECT_ROOT / "data" / "high_strength_steering.json"


def steer_completion(client: NeuronpediaClient, prompt: str, strength: float) -> dict:
    """Call the completion steer endpoint (/api/steer)."""
    return client.steer(
        prompt=prompt,
        model_id=COMPLETION_MODEL_ID,
        features=[{**FEATURE, "strength": strength}],
        temperature=0.5,
        n_tokens=100,
        freq_penalty=2,
        seed=42,
        strength_multiplier=4,
        steer_method="SIMPLE_ADDITIVE",
    )


def steer_chat_ortho(client: NeuronpediaClient, prompt: str, strength: float) -> dict:
    """Call the chat steer endpoint with ORTHOGONAL_DECOMP method."""
    return client.steer_chat(
        messages=[{"role": "user", "content": prompt}],
        features=[{**FEATURE, "strength": strength}],
        model_id=CHAT_MODEL_ID,
        temperature=0.5,
        n_tokens=100,
        freq_penalty=2,
        seed=42,
        strength_multiplier=4,
        steer_special_tokens=True,
        steer_method="ORTHOGONAL_DECOMP",
    )


def run_completion_sweep(client: NeuronpediaClient) -> list[dict]:
    """Sweep prompts x strengths using the completion /api/steer endpoint."""
    results = []
    total = len(PROMPTS) * len(STRENGTHS)
    idx = 0

    print("=" * 80)
    print("PART 1: COMPLETION ENDPOINT SWEEP (SIMPLE_ADDITIVE)")
    print(f"  Model: {COMPLETION_MODEL_ID}")
    print(f"  Strengths: {STRENGTHS}")
    print(f"  Prompts: {len(PROMPTS)}")
    print(f"  Total calls: {total}")
    print("=" * 80)

    for prompt in PROMPTS:
        for strength in STRENGTHS:
            idx += 1
            print(f"\n[{idx}/{total}] prompt={prompt[:50]!r}  strength={strength}")

            record = {
                "endpoint": "completion",
                "method": "SIMPLE_ADDITIVE",
                "prompt": prompt,
                "strength": strength,
                "steered_text": None,
                "default_text": None,
                "share_url": None,
                "error": None,
            }

            try:
                data = steer_completion(client, prompt, strength)

                record["steered_text"] = extract_completion_response_text(
                    data.get("STEERED", data.get("steered"))
                )
                record["default_text"] = extract_completion_response_text(
                    data.get("DEFAULT", data.get("default"))
                )
                record["share_url"] = data.get("shareUrl")

                keyword_count, matched_keywords = count_fixation_keywords(
                    record["steered_text"] or ""
                )
                record["keyword_count"] = keyword_count
                record["keywords_matched"] = matched_keywords

                preview = (record["steered_text"] or "")[:200].replace("\n", " ")
                print(f"    steered ({keyword_count} kw): {preview!r}")
            except Exception as exc:
                record["error"] = str(exc)
                record["keyword_count"] = 0
                record["keywords_matched"] = []
                print(f"    ERROR: {exc}")

            results.append(record)

            if idx < total:
                time.sleep(DELAY_SECONDS)

    return results


def run_chat_ortho_comparison(client: NeuronpediaClient) -> list[dict]:
    """Run the chat endpoint with ORTHOGONAL_DECOMP at strength 200."""
    results = []
    strength = 200
    total = len(PROMPTS)

    print("\n" + "=" * 80)
    print("PART 2: CHAT ENDPOINT — ORTHOGONAL_DECOMP (strength=200)")
    print(f"  Model: {CHAT_MODEL_ID}")
    print(f"  Total calls: {total}")
    print("=" * 80)

    for idx, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{idx}/{total}] prompt={prompt[:50]!r}  strength={strength}")

        record = {
            "endpoint": "chat",
            "method": "ORTHOGONAL_DECOMP",
            "prompt": prompt,
            "strength": strength,
            "steered_text": None,
            "default_text": None,
            "share_url": None,
            "error": None,
        }

        try:
            data = steer_chat_ortho(client, prompt, strength)

            steered_section = data.get("STEERED", data.get("steered"))
            default_section = data.get("DEFAULT", data.get("default"))

            if isinstance(steered_section, dict):
                record["steered_raw"] = steered_section.get("raw", "")
            if isinstance(default_section, dict):
                record["default_raw"] = default_section.get("raw", "")

            record["steered_text"] = extract_chat_response_text(steered_section)
            record["default_text"] = extract_chat_response_text(default_section)
            if not record["steered_text"]:
                record["steered_text"] = record.get("steered_raw", "")
            if not record["default_text"]:
                record["default_text"] = record.get("default_raw", "")
            record["share_url"] = data.get("shareUrl")

            keyword_count, matched_keywords = count_fixation_keywords(
                record["steered_text"] or ""
            )
            record["keyword_count"] = keyword_count
            record["keywords_matched"] = matched_keywords

            preview = (record["steered_text"] or "")[:200].replace("\n", " ")
            print(f"    steered ({keyword_count} kw): {preview!r}")
        except Exception as exc:
            record["error"] = str(exc)
            record["keyword_count"] = 0
            record["keywords_matched"] = []
            print(f"    ERROR: {exc}")

        results.append(record)

        if idx < total:
            time.sleep(DELAY_SECONDS)

    return results


def analyze_and_print(
    completion_results: list[dict],
    chat_ortho_results: list[dict],
) -> dict:
    """Analyze results, print summary tables, return combined data."""
    print("\n" + "=" * 80)
    print("RESULTS: COMPLETION ENDPOINT (SIMPLE_ADDITIVE)")
    print("=" * 80)

    summary_completion = []
    print(
        f"\n{'Strength':>10}  {'Responses':>10}  {'Fixated':>8}  "
        f"{'Fix Rate':>10}  {'Avg KW':>8}  {'Max KW':>8}"
    )
    print("-" * 65)

    for row in summarize_fixation_by_condition(
        completion_results,
        "strength",
    ):
        summary_row = {
            "strength": row["condition"],
            "num_responses": row["num_responses"],
            "fixated_count": row["fixated_count"],
            "fixation_rate": row["fixation_rate"],
            "avg_keyword_count": row["avg_keyword_count"],
            "max_keyword_count": row["max_keyword_count"],
        }
        summary_completion.append(summary_row)
        print(
            f"{summary_row['strength']:>10}  {summary_row['num_responses']:>10}  "
            f"{summary_row['fixated_count']:>8}  "
            f"{summary_row['fixation_rate']:>9.1%}  "
            f"{summary_row['avg_keyword_count']:>8.2f}  "
            f"{summary_row['max_keyword_count']:>8}"
        )
    print("-" * 65)

    print("\n" + "-" * 80)
    print("DETAILED COMPLETION RESULTS")
    print("-" * 80)
    for record in completion_results:
        steered = (record.get("steered_text") or "")[:200].replace("\n", " ")
        print(f"\n  prompt:    {record['prompt']!r}")
        print(f"  strength:  {record['strength']}")
        print(
            f"  keywords:  {record.get('keyword_count', 0)} "
            f"{record.get('keywords_matched', [])}"
        )
        print(f"  steered:   {steered!r}")
        if record.get("error"):
            print(f"  ERROR:     {record['error']}")

    print("\n" + "=" * 80)
    print("RESULTS: CHAT ENDPOINT (ORTHOGONAL_DECOMP, strength=200)")
    print("=" * 80)

    summary_chat = []
    for record in chat_ortho_results:
        steered = (record.get("steered_text") or "")[:200].replace("\n", " ")
        print(f"\n  prompt:    {record['prompt']!r}")
        print(
            f"  keywords:  {record.get('keyword_count', 0)} "
            f"{record.get('keywords_matched', [])}"
        )
        print(f"  steered:   {steered!r}")
        if record.get("error"):
            print(f"  ERROR:     {record['error']}")
        summary_chat.append(
            {
                "prompt": record["prompt"],
                "keyword_count": record.get("keyword_count", 0),
                "keywords_matched": record.get("keywords_matched", []),
            }
        )

    chat_fixated = sum(
        1 for record in chat_ortho_results if record.get("keyword_count", 0) > 0
    )
    chat_total = len(chat_ortho_results)
    chat_avg_kw = (
        sum(record.get("keyword_count", 0) for record in chat_ortho_results)
        / chat_total
        if chat_total
        else 0
    )
    print(
        f"\n  Chat ORTHO_DECOMP fixation: {chat_fixated}/{chat_total} "
        f"({chat_fixated / chat_total if chat_total else 0:.1%}), "
        f"avg kw = {chat_avg_kw:.2f}"
    )

    print("\n" + "=" * 80)
    print("FIXATION SUMMARY TABLE")
    print("=" * 80)
    print(
        f"\n{'Endpoint':<20} {'Method':<22} {'Strength':>8} {'Fixated':>8} "
        f"{'Total':>6} {'Rate':>8} {'Avg KW':>8}"
    )
    print("-" * 85)
    for row in summary_completion:
        print(
            f"{'completion':<20} {'SIMPLE_ADDITIVE':<22} "
            f"{row['strength']:>8} {row['fixated_count']:>8} "
            f"{row['num_responses']:>6} {row['fixation_rate']:>7.1%} "
            f"{row['avg_keyword_count']:>8.2f}"
        )
    print(
        f"{'chat':<20} {'ORTHOGONAL_DECOMP':<22} {'200':>8} "
        f"{chat_fixated:>8} {chat_total:>6} "
        f"{chat_fixated / chat_total if chat_total else 0:>7.1%} "
        f"{chat_avg_kw:>8.2f}"
    )
    print("-" * 85)

    return {
        "experiment": "08_high_strength_steering",
        "feature": FEATURE,
        "completion_model": COMPLETION_MODEL_ID,
        "chat_model": CHAT_MODEL_ID,
        "prompts": PROMPTS,
        "strengths_tested": STRENGTHS,
        "fixation_keywords": FIXATION_KEYWORDS,
        "summary_completion_by_strength": summary_completion,
        "summary_chat_orthogonal_decomp": {
            "strength": 200,
            "fixated": chat_fixated,
            "total": chat_total,
            "fixation_rate": round(chat_fixated / chat_total, 3)
            if chat_total
            else 0,
            "avg_keyword_count": round(chat_avg_kw, 2),
        },
        "completion_results": completion_results,
        "chat_ortho_results": chat_ortho_results,
    }


def main() -> None:
    print("Experiment 08: High-Strength Steering (Completion + Chat ORTHO)")
    print(f"  Feature: {FEATURE}")
    print(f"  Completion model: {COMPLETION_MODEL_ID}")
    print(f"  Chat model: {CHAT_MODEL_ID}")
    print(f"  Completion strengths: {STRENGTHS}")
    print(f"  Prompts: {len(PROMPTS)}")
    total_calls = len(PROMPTS) * len(STRENGTHS) + len(PROMPTS)
    print(
        f"  Total API calls: {total_calls} "
        f"({len(PROMPTS) * len(STRENGTHS)} completion + {len(PROMPTS)} chat)"
    )
    print()

    client = NeuronpediaClient(api_key=load_api_key())
    try:
        completion_results = run_completion_sweep(client)

        print("\n--- Pausing 3s before chat experiments ---")
        time.sleep(3)

        chat_ortho_results = run_chat_ortho_comparison(client)
    finally:
        client.close()

    output = analyze_and_print(completion_results, chat_ortho_results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)
    print(f"\nAll results saved to {OUTPUT_PATH}")

    all_results = completion_results + chat_ortho_results
    errors = [record for record in all_results if record.get("error")]
    if errors:
        print(f"\nWARNING: {len(errors)} calls failed out of {len(all_results)}")
        for error_record in errors:
            print(
                f"  - [{error_record['endpoint']}] "
                f"prompt={error_record['prompt'][:40]!r} "
                f"strength={error_record['strength']}: "
                f"{error_record['error'][:120]}"
            )
    else:
        print(f"\nAll {len(all_results)} API calls succeeded.")


if __name__ == "__main__":
    main()
