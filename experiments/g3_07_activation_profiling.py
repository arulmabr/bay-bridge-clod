"""
Experiment g3_07: Activation Profiling on Gemma 3 Models via Neuronpedia API
=============================================================================
Test whether the activation/new endpoint works for Gemma 3 model IDs.
If it does, profile multiple features across layers on bridge-related texts.

Steps:
  1. Feature lookup (GET) on gemma-3-1b at several indices
  2. Activation profiling (POST) on a single feature
  3. If working, sweep layers x indices on Bay Bridge / GGB texts
  4. Fall back to alternative model IDs / source formats if needed

Outputs:
    data/gemma3_activation_profiling.json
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
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_activation_profiling.json"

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
HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

DELAY = 2.0  # seconds between calls

# Texts for profiling
BAY_BRIDGE_TEXT = "The Bay Bridge connects San Francisco to Oakland"
GGB_TEXT = "The Golden Gate Bridge is an iconic suspension bridge in San Francisco"

# Layers to try for Gemma 3 1B (26 layers total; curated spread)
LAYERS = [7, 13, 17, 22]

# Feature indices to probe
FEATURE_INDICES = [100, 500, 1000, 5000]

# Model/source combinations to try, in order of priority
MODEL_SOURCE_COMBOS = [
    ("gemma-3-1b", "{layer}-gemmascope-2-res-16k"),
    ("gemma-3-4b", "{layer}-gemmascope-2-res-16k"),
    ("gemma-3-1b-it", "{layer}-gemmascope-2-res-16k"),
    ("gemma-3-1b", "{layer}-res-16k"),
    ("gemma-3-1b", "gemmascope-2-res-16k"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def snippet(resp: requests.Response, n: int = 300) -> str:
    return resp.text[:n]


def feature_lookup(model_id: str, source: str, index: int) -> dict:
    """GET /api/feature/{model}/{source}/{index}"""
    url = f"{BASE_URL}/feature/{model_id}/{source}/{index}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        return {
            "status": r.status_code,
            "snippet": snippet(r),
            "json": r.json() if r.status_code == 200 else None,
        }
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:300], "json": None}


def activation_new(model_id: str, source: str, index: int, text: str) -> dict:
    """POST /api/activation/new"""
    url = f"{BASE_URL}/activation/new"
    payload = {
        "feature": {
            "modelId": model_id,
            "source": source,
            "index": str(index),
        },
        "customText": text,
    }
    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=60)
        return {
            "status": r.status_code,
            "snippet": snippet(r),
            "json": r.json() if r.status_code == 200 else None,
        }
    except Exception as e:
        return {"status": "ERROR", "snippet": str(e)[:300], "json": None}


def parse_activation_response(raw_json: dict) -> dict:
    """Extract tokens, values, max_activation from an activation response."""
    if raw_json is None:
        return {"tokens": [], "values": [], "max_activation": 0.0, "nonzero_tokens": []}
    tokens = raw_json.get("tokens", [])
    values = raw_json.get("values", raw_json.get("activations", []))
    if values and isinstance(values[0], list):
        values = values[0]
    max_val = max(values) if values else 0.0
    nonzero = [
        {"token": tokens[i], "index": i, "value": values[i]}
        for i in range(min(len(tokens), len(values)))
        if values[i] != 0
    ]
    return {
        "tokens": tokens,
        "values": values,
        "max_activation": max_val,
        "nonzero_tokens": nonzero,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    results = {
        "feature_lookup_tests": [],
        "activation_tests": [],
        "working_combo": None,
        "multi_layer_profiling": [],
        "fallback_attempts": [],
        "summary": {},
    }

    # ===================================================================
    # STEP 1: Feature lookup on gemma-3-1b, layer 13 source, multiple indices
    # ===================================================================
    print("=" * 70)
    print("STEP 1: Feature lookup tests (GET)")
    print("=" * 70)

    primary_model = "gemma-3-1b"
    primary_source = "13-gemmascope-2-res-16k"
    lookup_indices = [100, 500, 1000, 5000, 10000]

    feature_lookup_ok = False
    for idx in lookup_indices:
        print(f"\n  GET /feature/{primary_model}/{primary_source}/{idx}")
        res = feature_lookup(primary_model, primary_source, idx)
        status = res["status"]
        ok = status == 200
        if ok:
            feature_lookup_ok = True
        entry = {
            "model": primary_model,
            "source": primary_source,
            "index": idx,
            "status": status,
            "ok": ok,
            "snippet": res["snippet"][:200],
        }
        # If we got JSON, extract explanation if available
        if res["json"]:
            explanation = res["json"].get("explanations", [{}])
            if explanation:
                entry["explanation"] = explanation[0].get("description", "N/A")
            entry["has_data"] = True
        else:
            entry["has_data"] = False

        results["feature_lookup_tests"].append(entry)
        print(f"    status={status}  ok={ok}")
        if entry.get("explanation"):
            print(f"    explanation: {entry['explanation'][:120]}")
        time.sleep(DELAY)

    print(f"\n  Feature lookup working: {feature_lookup_ok}")

    # ===================================================================
    # STEP 2: Test activation/new endpoint
    # ===================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Activation profiling test (POST activation/new)")
    print("=" * 70)

    activation_ok = False
    working_model = None
    working_source_template = None

    # Try the primary combo first
    print(f"\n  POST activation/new  model={primary_model}  source={primary_source}  index=100")
    res = activation_new(primary_model, primary_source, 100, BAY_BRIDGE_TEXT)
    status = res["status"]
    entry = {
        "model": primary_model,
        "source": primary_source,
        "index": 100,
        "text": BAY_BRIDGE_TEXT,
        "status": status,
        "ok": status == 200,
        "snippet": res["snippet"][:200],
    }

    if status == 200 and res["json"]:
        parsed = parse_activation_response(res["json"])
        entry["tokens"] = parsed["tokens"]
        entry["values"] = parsed["values"]
        entry["max_activation"] = parsed["max_activation"]
        entry["nonzero_tokens"] = parsed["nonzero_tokens"]
        activation_ok = True
        working_model = primary_model
        working_source_template = "{layer}-gemmascope-2-res-16k"
        print(f"    status=200  WORKS!")
        print(f"    tokens: {parsed['tokens']}")
        print(f"    max_activation: {parsed['max_activation']:.4f}")
        if parsed["nonzero_tokens"]:
            nz = ", ".join(f"{p['token']!r}({p['value']:.2f})" for p in parsed["nonzero_tokens"])
            print(f"    nonzero: {nz}")
    else:
        print(f"    status={status}  FAILED")
        print(f"    snippet: {res['snippet'][:200]}")

    results["activation_tests"].append(entry)
    time.sleep(DELAY)

    # ===================================================================
    # STEP 3 (fallback): Try alternative model/source combos if needed
    # ===================================================================
    if not activation_ok:
        print("\n" + "=" * 70)
        print("STEP 3: Trying alternative model/source combinations")
        print("=" * 70)

        for model_id, source_template in MODEL_SOURCE_COMBOS:
            # Format the source with layer 13 for testing
            if "{layer}" in source_template:
                source = source_template.format(layer=13)
            else:
                source = source_template

            # Skip the primary combo we already tested
            if model_id == primary_model and source == primary_source:
                continue

            print(f"\n  Trying: model={model_id}  source={source}")

            # First try feature lookup
            res_lookup = feature_lookup(model_id, source, 100)
            print(f"    feature_lookup: status={res_lookup['status']}")
            time.sleep(DELAY)

            # Then try activation
            res_act = activation_new(model_id, source, 100, BAY_BRIDGE_TEXT)
            act_status = res_act["status"]
            fallback_entry = {
                "model": model_id,
                "source": source,
                "source_template": source_template,
                "feature_lookup_status": res_lookup["status"],
                "activation_status": act_status,
                "snippet": res_act["snippet"][:200],
            }

            if act_status == 200 and res_act["json"]:
                parsed = parse_activation_response(res_act["json"])
                fallback_entry["tokens"] = parsed["tokens"]
                fallback_entry["values"] = parsed["values"]
                fallback_entry["max_activation"] = parsed["max_activation"]
                activation_ok = True
                working_model = model_id
                working_source_template = source_template
                print(f"    activation/new: status=200  WORKS!")
                print(f"    max_activation: {parsed['max_activation']:.4f}")
                results["fallback_attempts"].append(fallback_entry)
                time.sleep(DELAY)
                break
            else:
                print(f"    activation/new: status={act_status}  FAILED")

            results["fallback_attempts"].append(fallback_entry)
            time.sleep(DELAY)

    if activation_ok:
        results["working_combo"] = {
            "model": working_model,
            "source_template": working_source_template,
        }
        print(f"\n  WORKING COMBO: model={working_model}  source_template={working_source_template}")
    else:
        print("\n  NO WORKING COMBO FOUND for activation/new endpoint.")

    # ===================================================================
    # STEP 4: Multi-layer, multi-feature profiling (if activation works)
    # ===================================================================
    if activation_ok:
        print("\n" + "=" * 70)
        print("STEP 4: Multi-layer, multi-feature activation profiling")
        print("=" * 70)

        texts_to_profile = {
            "Bay Bridge": BAY_BRIDGE_TEXT,
            "Golden Gate Bridge": GGB_TEXT,
        }

        total = len(LAYERS) * len(FEATURE_INDICES) * len(texts_to_profile)
        call_num = 0

        for layer in LAYERS:
            if "{layer}" in working_source_template:
                source = working_source_template.format(layer=layer)
            else:
                source = working_source_template

            print(f"\n  --- Layer {layer} (source={source}) ---")

            for feat_idx in FEATURE_INDICES:
                for text_label, text in texts_to_profile.items():
                    call_num += 1
                    print(f"\n  [{call_num}/{total}] L{layer} F{feat_idx} | {text_label}")

                    res = activation_new(working_model, source, feat_idx, text)
                    status = res["status"]
                    entry = {
                        "layer": layer,
                        "source": source,
                        "feature_index": feat_idx,
                        "text_label": text_label,
                        "text": text,
                        "model": working_model,
                        "status": status,
                    }

                    if status == 200 and res["json"]:
                        parsed = parse_activation_response(res["json"])
                        entry["tokens"] = parsed["tokens"]
                        entry["values"] = parsed["values"]
                        entry["max_activation"] = parsed["max_activation"]
                        entry["nonzero_tokens"] = parsed["nonzero_tokens"]
                        print(f"    max_act={parsed['max_activation']:.4f}")
                        if parsed["nonzero_tokens"]:
                            nz = ", ".join(
                                f"{p['token']!r}({p['value']:.2f})"
                                for p in parsed["nonzero_tokens"][:5]
                            )
                            print(f"    nonzero (top 5): {nz}")
                        else:
                            print(f"    (no activations)")
                    else:
                        entry["error"] = res["snippet"][:200]
                        print(f"    FAILED status={status}")

                    results["multi_layer_profiling"].append(entry)
                    time.sleep(DELAY)

    # ===================================================================
    # STEP 5: Summary
    # ===================================================================
    print("\n" + "#" * 70)
    print("SUMMARY")
    print("#" * 70)

    # Feature lookup summary
    lookup_ok = sum(1 for r in results["feature_lookup_tests"] if r.get("ok"))
    lookup_total = len(results["feature_lookup_tests"])
    print(f"\n  Feature lookup: {lookup_ok}/{lookup_total} succeeded")

    # Activation endpoint
    if activation_ok:
        print(f"  Activation endpoint: WORKS with model={working_model}, source_template={working_source_template}")
    else:
        print(f"  Activation endpoint: DOES NOT WORK with any tested combo")

    # Multi-layer profiling summary
    profiling = results["multi_layer_profiling"]
    if profiling:
        print(f"\n  Multi-layer profiling: {len(profiling)} calls made")

        # Count successes vs failures
        ok_calls = [r for r in profiling if r.get("status") == 200]
        err_calls = [r for r in profiling if r.get("status") != 200]
        print(f"    Successes: {len(ok_calls)}")
        print(f"    Failures: {len(err_calls)}")

        # Find features that activated
        activated = [r for r in ok_calls if r.get("max_activation", 0) > 0]
        print(f"    Features with nonzero activation: {len(activated)}/{len(ok_calls)}")

        if activated:
            print(f"\n  --- Features with activations ---")
            print(f"  {'Layer':>5} {'Index':>6} {'Text Label':<22} {'Max Act':>8}  Nonzero Tokens")
            print(f"  {'-'*75}")

            # Sort by max activation descending
            for r in sorted(activated, key=lambda x: x.get("max_activation", 0), reverse=True):
                nz_str = ""
                if r.get("nonzero_tokens"):
                    nz_str = ", ".join(
                        f"{p['token']!r}({p['value']:.2f})"
                        for p in r["nonzero_tokens"][:3]
                    )
                print(
                    f"  {r['layer']:>5} {r['feature_index']:>6} "
                    f"{r['text_label']:<22} {r['max_activation']:>8.4f}  {nz_str}"
                )

            # Check for Bay Bridge vs GGB differences
            print(f"\n  --- Bay Bridge vs GGB comparison ---")
            for layer in LAYERS:
                for feat_idx in FEATURE_INDICES:
                    bb_results = [
                        r for r in ok_calls
                        if r["layer"] == layer
                        and r["feature_index"] == feat_idx
                        and r["text_label"] == "Bay Bridge"
                    ]
                    ggb_results = [
                        r for r in ok_calls
                        if r["layer"] == layer
                        and r["feature_index"] == feat_idx
                        and r["text_label"] == "Golden Gate Bridge"
                    ]
                    bb_max = bb_results[0].get("max_activation", 0) if bb_results else 0
                    ggb_max = ggb_results[0].get("max_activation", 0) if ggb_results else 0

                    if bb_max > 0 or ggb_max > 0:
                        diff_str = ""
                        if bb_max > 0 and ggb_max > 0:
                            ratio = bb_max / ggb_max if ggb_max > 0 else float("inf")
                            diff_str = f"  ratio(BB/GGB)={ratio:.2f}"
                        elif bb_max > 0:
                            diff_str = "  BB only"
                        else:
                            diff_str = "  GGB only"
                        print(
                            f"    L{layer} F{feat_idx}: BB={bb_max:.4f}  GGB={ggb_max:.4f}{diff_str}"
                        )
        else:
            print(f"\n  No features showed nonzero activation (all were silent on these texts).")
    else:
        print(f"\n  Multi-layer profiling: skipped (activation endpoint not working)")

    # Summary dict
    results["summary"] = {
        "feature_lookup_working": feature_lookup_ok,
        "feature_lookup_ok_count": lookup_ok,
        "feature_lookup_total": lookup_total,
        "activation_endpoint_working": activation_ok,
        "working_model": working_model,
        "working_source_template": working_source_template,
        "profiling_calls_total": len(profiling),
        "profiling_calls_ok": len([r for r in profiling if r.get("status") == 200]),
        "features_with_activation": len(
            [r for r in profiling if r.get("max_activation", 0) > 0]
        ),
        "layers_tested": LAYERS,
        "indices_tested": FEATURE_INDICES,
    }

    # ===================================================================
    # Save results
    # ===================================================================
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to {OUTPUT_PATH}")

    # Final verdict
    print(f"\n{'='*70}")
    print("WHAT WORKS AND WHAT DOESN'T")
    print("=" * 70)
    if feature_lookup_ok:
        print("  [WORKS] Feature lookup (GET /api/feature/gemma-3-1b/...)")
    else:
        print("  [FAIL]  Feature lookup (GET /api/feature/gemma-3-1b/...)")

    if activation_ok:
        print(f"  [WORKS] Activation profiling (POST /api/activation/new) with {working_model}")
    else:
        print("  [FAIL]  Activation profiling (POST /api/activation/new) -- none of the tested combos worked")
        if results["fallback_attempts"]:
            print("  Fallback attempts:")
            for fb in results["fallback_attempts"]:
                print(f"    {fb['model']} / {fb['source']} => activation={fb['activation_status']}")

    print()


if __name__ == "__main__":
    main()
