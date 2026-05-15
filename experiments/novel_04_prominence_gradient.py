"""
Experiment novel_04: Cultural Prominence Gradient
===================================================
Tests whether cultural prominence predicts monosemantic feature existence.
Scans landmarks of varying prominence to see which get dedicated SAE features
vs decompose into component features.

Hypothesis: Very prominent landmarks (Eiffel Tower, Statue of Liberty, Golden
Gate Bridge) will have dedicated monosemantic features, while less prominent
landmarks (Carquinez Bridge, Dumbarton Bridge) will decompose into generic
component features (e.g., "bridge" + "location").

Outputs:
    data/prominence_gradient_results.json
"""

import json
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Parse API key from .env manually (no dotenv dependency)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

API_KEY = None
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line.startswith("#") or not line:
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            if key.strip() == "NEURONPEDIA_API_KEY":
                API_KEY = value.strip()
                break

if not API_KEY:
    raise RuntimeError("NEURONPEDIA_API_KEY not found in .env")

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = "gemma-2-2b"
LAYERS = [21, 22]
DELAY_SECONDS = 2.0
MAX_RETRIES = 3
RETRY_BACKOFF = 5.0

TOPK_URL = "https://www.neuronpedia.org/api/search-topk-by-token"
FEATURE_URL_TEMPLATE = "https://www.neuronpedia.org/api/feature/{model}/{source}/{index}"

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

OUTPUT_PATH = PROJECT_ROOT / "data" / "prominence_gradient_results.json"

# ---------------------------------------------------------------------------
# Landmark definitions with prominence tiers
# ---------------------------------------------------------------------------
LANDMARKS = [
    # Very Prominent (expect dedicated features)
    {
        "name": "Eiffel Tower",
        "prominence": "very_high",
        "text": "The Eiffel Tower is a famous landmark in Paris, France.",
        "name_tokens_hint": ["Eiffel", "Tower"],
    },
    {
        "name": "Statue of Liberty",
        "prominence": "very_high",
        "text": "The Statue of Liberty stands in New York Harbor.",
        "name_tokens_hint": ["Statue", "Liberty"],
    },
    {
        "name": "Golden Gate Bridge",
        "prominence": "very_high",
        "text": "The Golden Gate Bridge is an iconic bridge in San Francisco.",
        "name_tokens_hint": ["Golden", "Gate", "Bridge"],
    },
    # Moderately Prominent
    {
        "name": "Bay Bridge",
        "prominence": "moderate",
        "text": "The Bay Bridge connects San Francisco to Oakland.",
        "name_tokens_hint": ["Bay", "Bridge"],
    },
    {
        "name": "Brooklyn Bridge",
        "prominence": "moderate",
        "text": "The Brooklyn Bridge connects Manhattan to Brooklyn.",
        "name_tokens_hint": ["Brooklyn", "Bridge"],
    },
    {
        "name": "Tower Bridge",
        "prominence": "moderate",
        "text": "Tower Bridge is a famous bridge over the Thames in London.",
        "name_tokens_hint": ["Tower", "Bridge"],
    },
    # Low Prominence (expect decomposition)
    {
        "name": "Richmond-San Rafael Bridge",
        "prominence": "low",
        "text": "The Richmond-San Rafael Bridge crosses the San Francisco Bay.",
        "name_tokens_hint": ["Richmond", "San", "Rafael", "Bridge"],
    },
    {
        "name": "Carquinez Bridge",
        "prominence": "low",
        "text": "The Carquinez Bridge connects Crockett to Vallejo.",
        "name_tokens_hint": ["Car", "quinez", "Bridge"],
    },
    {
        "name": "Dumbarton Bridge",
        "prominence": "low",
        "text": "The Dumbarton Bridge is the southernmost bridge across San Francisco Bay.",
        "name_tokens_hint": ["Dumbarton", "Bridge"],
    },
]

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_call_with_retry(method, url, **kwargs):
    """Make an API call with retry logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if method == "POST":
                resp = requests.post(url, **kwargs)
            else:
                resp = requests.get(url, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            print(f"    [Attempt {attempt}/{MAX_RETRIES}] HTTP {status}: {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise
        except requests.exceptions.RequestException as exc:
            print(f"    [Attempt {attempt}/{MAX_RETRIES}] Request error: {exc}")
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def search_topk_by_token(text: str, layer: int) -> dict:
    """Call Neuronpedia search-topk-by-token for a given text and layer."""
    source = f"{layer}-gemmascope-res-16k"
    payload = {
        "modelId": MODEL_ID,
        "source": source,
        "text": text,
        "numResults": 20,
        "ignoreBos": True,
        "densityThreshold": 0.01,
    }
    return api_call_with_retry(
        "POST", TOPK_URL, headers=HEADERS, json=payload, timeout=60
    )


def get_feature_info(layer: int, index: int) -> dict:
    """Look up a feature's explanation on Neuronpedia."""
    source = f"{layer}-gemmascope-res-16k"
    url = FEATURE_URL_TEMPLATE.format(model=MODEL_ID, source=source, index=index)
    return api_call_with_retry(
        "GET", url, headers={"X-Api-Key": API_KEY}, timeout=30
    )


def extract_explanation(feat_data: dict) -> str:
    """Extract explanation text from feature API response."""
    explanations = feat_data.get("explanations", [])
    if explanations:
        return explanations[0].get("description", "(no description)")
    return feat_data.get("explanation", "(no explanation found)")


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_topk_response(raw: dict) -> list:
    """
    Parse the topk-by-token response into a list of token entries.
    Each entry: {token, position, features: [{featureIndex, activation}, ...]}
    """
    results_list = raw.get("results", raw) if isinstance(raw, dict) else raw
    if not isinstance(results_list, list):
        results_list = []

    parsed = []
    for token_entry in results_list:
        token_str = token_entry.get("token", "")
        position = token_entry.get("position", None)
        top_features = token_entry.get("topFeatures", token_entry.get("features", []))

        features = []
        for feat in top_features:
            feat_idx = feat.get("featureIndex", feat.get("feature_index", feat.get("index")))
            act_val = feat.get("activationValue", feat.get("activation_value", feat.get("value", 0)))
            if feat_idx is not None:
                features.append({
                    "featureIndex": int(feat_idx),
                    "activation": float(act_val),
                })

        parsed.append({
            "token": token_str,
            "position": position,
            "features": features,
        })

    return parsed


def token_matches_hint(token_str: str, hint_tokens: list) -> bool:
    """Check if a token string matches any of the hint tokens."""
    token_clean = token_str.strip().replace("\u2581", "")  # strip sentencepiece marker
    for hint in hint_tokens:
        # Check exact match, case-insensitive substring, or partial match
        if hint.lower() in token_clean.lower():
            return True
        if token_clean.lower() in hint.lower() and len(token_clean) >= 2:
            return True
    return False


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def analyze_landmark(parsed_tokens: list, name_tokens_hint: list) -> dict:
    """
    Analyze a single landmark's activation pattern.

    Returns:
        dict with analysis metrics:
        - landmark_token_indices: positions matching the landmark name
        - features_on_landmark: {feat_idx: {tokens, max_act, positions}}
        - shared_features: features firing on 2+ landmark-name tokens
        - all_token_mean_act: mean activation across all tokens
        - max_landmark_act: max activation on any landmark token
        - specificity_ratio: max_landmark_act / all_token_mean_act
        - num_features_on_landmark: count of unique features on landmark tokens
        - classification: "Dedicated feature" / "Decomposed" / "Mixed"
    """
    # Identify which tokens belong to the landmark name
    landmark_positions = []
    non_landmark_positions = []

    for entry in parsed_tokens:
        if token_matches_hint(entry["token"], name_tokens_hint):
            landmark_positions.append(entry)
        else:
            non_landmark_positions.append(entry)

    # Collect features on landmark-name tokens
    # feature_idx -> {tokens: set, max_act, all_activations: list, positions: list}
    features_on_landmark = {}
    for entry in landmark_positions:
        for feat in entry["features"]:
            fi = feat["featureIndex"]
            act = feat["activation"]
            if fi not in features_on_landmark:
                features_on_landmark[fi] = {
                    "tokens": set(),
                    "max_activation": 0.0,
                    "all_activations": [],
                    "positions": [],
                }
            features_on_landmark[fi]["tokens"].add(entry["token"].strip())
            features_on_landmark[fi]["max_activation"] = max(
                features_on_landmark[fi]["max_activation"], act
            )
            features_on_landmark[fi]["all_activations"].append(act)
            features_on_landmark[fi]["positions"].append(entry["position"])

    # Find features shared across multiple landmark-name tokens
    shared_features = {
        fi: info for fi, info in features_on_landmark.items()
        if len(info["tokens"]) >= 2
    }

    # Compute mean activation across ALL tokens (for specificity ratio)
    all_activations_all_tokens = []
    for entry in parsed_tokens:
        for feat in entry["features"]:
            all_activations_all_tokens.append(feat["activation"])

    all_token_mean_act = (
        sum(all_activations_all_tokens) / len(all_activations_all_tokens)
        if all_activations_all_tokens else 0.0
    )

    # Max activation on landmark tokens
    max_landmark_act = 0.0
    for info in features_on_landmark.values():
        max_landmark_act = max(max_landmark_act, info["max_activation"])

    # Specificity ratio
    specificity_ratio = (
        max_landmark_act / all_token_mean_act if all_token_mean_act > 0 else 0.0
    )

    # Count unique features on landmark tokens
    num_features_on_landmark = len(features_on_landmark)

    # Classification logic
    # "Dedicated feature" = a single feature fires strongly on 2+ name tokens
    # "Mixed" = some shared features but also many separate ones
    # "Decomposed" = different features activate on each name word
    if shared_features:
        # Check if a shared feature has high activation
        best_shared = max(shared_features.values(), key=lambda x: x["max_activation"])
        best_shared_act = best_shared["max_activation"]
        best_shared_n_tokens = len(best_shared["tokens"])

        # A feature covering many name tokens with high activation = dedicated
        name_token_count = len(set(
            entry["token"].strip() for entry in landmark_positions
        ))

        if best_shared_n_tokens >= max(2, name_token_count * 0.5) and best_shared_act > all_token_mean_act * 1.5:
            classification = "Dedicated feature"
        else:
            classification = "Mixed"
    else:
        classification = "Decomposed"

    # Serialize features_on_landmark for JSON
    features_on_landmark_serializable = {}
    for fi, info in features_on_landmark.items():
        features_on_landmark_serializable[str(fi)] = {
            "tokens": sorted(info["tokens"]),
            "max_activation": info["max_activation"],
            "all_activations": info["all_activations"],
            "positions": info["positions"],
        }

    shared_features_serializable = {}
    for fi, info in shared_features.items():
        shared_features_serializable[str(fi)] = {
            "tokens": sorted(info["tokens"]),
            "max_activation": info["max_activation"],
            "all_activations": info["all_activations"],
            "positions": info["positions"],
        }

    return {
        "landmark_tokens_found": [e["token"] for e in landmark_positions],
        "non_landmark_tokens": [e["token"] for e in non_landmark_positions],
        "features_on_landmark": features_on_landmark_serializable,
        "shared_features": shared_features_serializable,
        "all_token_mean_activation": round(all_token_mean_act, 2),
        "max_landmark_activation": round(max_landmark_act, 2),
        "specificity_ratio": round(specificity_ratio, 2),
        "num_features_on_landmark": num_features_on_landmark,
        "num_shared_features": len(shared_features),
        "classification": classification,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 90)
    print("Experiment novel_04: Cultural Prominence Gradient")
    print(f"Model: {MODEL_ID} | Layers: {LAYERS}")
    print(f"Landmarks: {len(LANDMARKS)} across 3 prominence tiers")
    print("=" * 90)

    all_results = {
        "metadata": {
            "model": MODEL_ID,
            "layers": LAYERS,
            "num_landmarks": len(LANDMARKS),
            "landmarks": [
                {"name": lm["name"], "prominence": lm["prominence"], "text": lm["text"]}
                for lm in LANDMARKS
            ],
        },
        "results_by_landmark": {},
    }

    # Track features to look up explanations for
    features_to_lookup = set()  # (layer, feature_index)

    # ------------------------------------------------------------------
    # Phase 1: Scan all landmarks at all layers
    # ------------------------------------------------------------------
    total_calls = len(LANDMARKS) * len(LAYERS)
    call_num = 0

    for lm in LANDMARKS:
        landmark_key = lm["name"]
        all_results["results_by_landmark"][landmark_key] = {
            "name": lm["name"],
            "prominence": lm["prominence"],
            "text": lm["text"],
            "layers": {},
        }

        for layer in LAYERS:
            call_num += 1
            print(f"\n[{call_num}/{total_calls}] Layer {layer} | {lm['name']} ({lm['prominence']})")
            print(f"  Text: {lm['text']}")

            try:
                raw = search_topk_by_token(lm["text"], layer)
                parsed = parse_topk_response(raw)

                # Print tokens found
                tokens_found = [f"{e['token']!r}" for e in parsed]
                print(f"  Tokens: {', '.join(tokens_found)}")

                # Analyze
                analysis = analyze_landmark(parsed, lm["name_tokens_hint"])

                print(f"  Landmark tokens matched: {analysis['landmark_tokens_found']}")
                print(f"  Features on landmark: {analysis['num_features_on_landmark']}")
                print(f"  Shared features (multi-token): {analysis['num_shared_features']}")
                print(f"  Max landmark activation: {analysis['max_landmark_activation']}")
                print(f"  Mean activation (all tokens): {analysis['all_token_mean_activation']}")
                print(f"  Specificity ratio: {analysis['specificity_ratio']}")
                print(f"  => Classification: {analysis['classification']}")

                # Collect top 3 features for explanation lookup
                # Sort features on landmark by max activation
                sorted_feats = sorted(
                    analysis["features_on_landmark"].items(),
                    key=lambda x: x[1]["max_activation"],
                    reverse=True,
                )
                for fi_str, _ in sorted_feats[:3]:
                    features_to_lookup.add((layer, int(fi_str)))

                # Also collect shared features
                for fi_str in analysis["shared_features"]:
                    features_to_lookup.add((layer, int(fi_str)))

                all_results["results_by_landmark"][landmark_key]["layers"][str(layer)] = {
                    "raw_response": raw,
                    "parsed_tokens": [
                        {"token": e["token"], "position": e["position"],
                         "features": e["features"]}
                        for e in parsed
                    ],
                    "analysis": analysis,
                }

            except Exception as exc:
                print(f"  ERROR: {exc}")
                all_results["results_by_landmark"][landmark_key]["layers"][str(layer)] = {
                    "error": str(exc),
                }

            # Polite delay
            if call_num < total_calls:
                time.sleep(DELAY_SECONDS)

    # ------------------------------------------------------------------
    # Phase 2: Look up feature explanations for top features
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("Phase 2: Feature Explanation Lookups")
    print(f"Looking up {len(features_to_lookup)} features...")
    print("=" * 90)

    explanations = {}
    features_sorted = sorted(features_to_lookup)

    for i, (layer, feat_idx) in enumerate(features_sorted):
        key = f"{layer}:{feat_idx}"
        print(f"  [{i+1}/{len(features_sorted)}] Feature {key} ... ", end="", flush=True)

        try:
            feat_data = get_feature_info(layer, feat_idx)
            desc = extract_explanation(feat_data)
            explanations[key] = {
                "layer": layer,
                "index": feat_idx,
                "explanation": desc,
                "url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{feat_idx}",
            }
            print(f"=> {desc[:80]}")
        except Exception as exc:
            print(f"ERROR: {exc}")
            explanations[key] = {
                "layer": layer,
                "index": feat_idx,
                "explanation": f"(lookup failed: {exc})",
                "url": f"https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{feat_idx}",
            }

        if i < len(features_sorted) - 1:
            time.sleep(DELAY_SECONDS)

    all_results["explanations"] = explanations

    # ------------------------------------------------------------------
    # Phase 3: Enrich results with explanations and build summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("Phase 3: Building Summary")
    print("=" * 90)

    # Attach top feature explanations to each landmark result
    for landmark_key, lm_data in all_results["results_by_landmark"].items():
        for layer_str, layer_data in lm_data["layers"].items():
            if "error" in layer_data:
                continue
            analysis = layer_data["analysis"]

            # Find the top feature by activation
            sorted_feats = sorted(
                analysis["features_on_landmark"].items(),
                key=lambda x: x[1]["max_activation"],
                reverse=True,
            )
            if sorted_feats:
                top_fi_str = sorted_feats[0][0]
                top_fi_info = sorted_feats[0][1]
                key = f"{layer_str}:{top_fi_str}"
                expl = explanations.get(key, {}).get("explanation", "?")
                analysis["top_feature"] = {
                    "index": int(top_fi_str),
                    "max_activation": top_fi_info["max_activation"],
                    "tokens": top_fi_info["tokens"],
                    "explanation": expl,
                }

            # Attach top 3 explanations
            top3_explanations = []
            for fi_str, fi_info in sorted_feats[:3]:
                key = f"{layer_str}:{fi_str}"
                expl = explanations.get(key, {}).get("explanation", "?")
                top3_explanations.append({
                    "index": int(fi_str),
                    "max_activation": fi_info["max_activation"],
                    "tokens": fi_info["tokens"],
                    "explanation": expl,
                })
            analysis["top_3_feature_explanations"] = top3_explanations

    # ------------------------------------------------------------------
    # Phase 4: Print summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("SUMMARY TABLE")
    print("=" * 90)

    # Header
    header = (
        f"{'Landmark':<30s} {'Prominence':<12s} {'Layer':<6s} "
        f"{'Type':<20s} {'Top Feat':<10s} {'Description':<40s} {'Max Act':<10s}"
    )
    print(header)
    print("-" * len(header))

    # Collect summary rows for JSON
    summary_rows = []

    for lm in LANDMARKS:
        landmark_key = lm["name"]
        lm_data = all_results["results_by_landmark"].get(landmark_key, {})

        for layer in LAYERS:
            layer_str = str(layer)
            layer_data = lm_data.get("layers", {}).get(layer_str, {})

            if "error" in layer_data or "analysis" not in layer_data:
                row = (
                    f"{lm['name']:<30s} {lm['prominence']:<12s} {layer_str:<6s} "
                    f"{'ERROR':<20s} {'?':<10s} {'(API error)':<40s} {'?':<10s}"
                )
                print(row)
                summary_rows.append({
                    "landmark": lm["name"],
                    "prominence": lm["prominence"],
                    "layer": layer,
                    "feature_type": "ERROR",
                    "top_feature": None,
                    "description": "(API error)",
                    "max_activation": None,
                })
                continue

            analysis = layer_data["analysis"]
            top = analysis.get("top_feature", {})
            feat_type = analysis["classification"]
            top_feat = str(top.get("index", "?"))
            desc = top.get("explanation", "?")[:40]
            max_act = str(round(top.get("max_activation", 0), 1))

            row = (
                f"{lm['name']:<30s} {lm['prominence']:<12s} {layer_str:<6s} "
                f"{feat_type:<20s} {top_feat:<10s} {desc:<40s} {max_act:<10s}"
            )
            print(row)

            summary_rows.append({
                "landmark": lm["name"],
                "prominence": lm["prominence"],
                "layer": layer,
                "feature_type": feat_type,
                "top_feature": top.get("index"),
                "description": top.get("explanation", "?"),
                "max_activation": top.get("max_activation"),
                "specificity_ratio": analysis["specificity_ratio"],
                "num_features_on_landmark": analysis["num_features_on_landmark"],
                "num_shared_features": analysis["num_shared_features"],
            })

    all_results["summary_table"] = summary_rows

    # ------------------------------------------------------------------
    # Phase 5: Cross-layer comparison
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("CROSS-LAYER COMPARISON (Layer 21 vs Layer 22)")
    print("=" * 90)

    for lm in LANDMARKS:
        landmark_key = lm["name"]
        lm_data = all_results["results_by_landmark"].get(landmark_key, {})

        l21 = lm_data.get("layers", {}).get("21", {})
        l22 = lm_data.get("layers", {}).get("22", {})

        a21 = l21.get("analysis", {})
        a22 = l22.get("analysis", {})

        c21 = a21.get("classification", "?")
        c22 = a22.get("classification", "?")
        s21 = a21.get("specificity_ratio", 0)
        s22 = a22.get("specificity_ratio", 0)

        same = "SAME" if c21 == c22 else "DIFFER"
        print(f"  {lm['name']:<30s} L21={c21:<20s} L22={c22:<20s} [{same}]  spec: {s21:.1f} / {s22:.1f}")

    # ------------------------------------------------------------------
    # Phase 6: Detailed analysis
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("ANALYSIS: Prominence vs Feature Structure")
    print("=" * 90)

    # Group by prominence tier
    tiers = {"very_high": [], "moderate": [], "low": []}
    for row in summary_rows:
        if row["feature_type"] != "ERROR":
            tiers[row["prominence"]].append(row)

    print("\n--- Specificity ratio by prominence tier ---")
    for tier_name, tier_label in [("very_high", "Very High"), ("moderate", "Moderate"), ("low", "Low")]:
        rows = tiers[tier_name]
        if rows:
            avg_spec = sum(r.get("specificity_ratio", 0) for r in rows) / len(rows)
            avg_feats = sum(r.get("num_features_on_landmark", 0) for r in rows) / len(rows)
            avg_shared = sum(r.get("num_shared_features", 0) for r in rows) / len(rows)
            avg_max_act = sum(r.get("max_activation", 0) or 0 for r in rows) / len(rows)
            dedicated = sum(1 for r in rows if r["feature_type"] == "Dedicated feature")
            mixed = sum(1 for r in rows if r["feature_type"] == "Mixed")
            decomposed = sum(1 for r in rows if r["feature_type"] == "Decomposed")
            print(f"\n  {tier_label} Prominence (n={len(rows)} layer-landmark pairs):")
            print(f"    Avg specificity ratio:  {avg_spec:.2f}")
            print(f"    Avg max activation:     {avg_max_act:.1f}")
            print(f"    Avg features on name:   {avg_feats:.1f}")
            print(f"    Avg shared features:    {avg_shared:.1f}")
            print(f"    Dedicated: {dedicated}  Mixed: {mixed}  Decomposed: {decomposed}")

    # Correlation analysis
    print("\n--- Correlation: Prominence vs Specificity ---")
    prominence_order = {"very_high": 3, "moderate": 2, "low": 1}
    valid_rows = [r for r in summary_rows if r.get("specificity_ratio") is not None]

    if len(valid_rows) >= 3:
        # Simple rank correlation (Spearman-like)
        xs = [prominence_order[r["prominence"]] for r in valid_rows]
        ys = [r["specificity_ratio"] for r in valid_rows]

        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / len(xs)
        std_x = (sum((x - mean_x) ** 2 for x in xs) / len(xs)) ** 0.5
        std_y = (sum((y - mean_y) ** 2 for y in ys) / len(ys)) ** 0.5
        correlation = cov / (std_x * std_y) if std_x > 0 and std_y > 0 else 0

        print(f"  Pearson correlation (prominence_rank vs specificity_ratio): {correlation:.3f}")
        if correlation > 0.3:
            print(f"  => POSITIVE correlation: higher prominence -> higher feature specificity")
        elif correlation < -0.3:
            print(f"  => NEGATIVE correlation (unexpected): lower prominence -> higher specificity")
        else:
            print(f"  => WEAK correlation: prominence does not strongly predict specificity")

    # Transition point analysis
    print("\n--- At what prominence level does decomposition begin? ---")
    for tier_name, tier_label in [("very_high", "Very High"), ("moderate", "Moderate"), ("low", "Low")]:
        rows = tiers[tier_name]
        if rows:
            types = [r["feature_type"] for r in rows]
            dedic_pct = types.count("Dedicated feature") / len(types) * 100
            decomp_pct = types.count("Decomposed") / len(types) * 100
            mixed_pct = types.count("Mixed") / len(types) * 100
            print(f"  {tier_label:>12s}: {dedic_pct:.0f}% dedicated, {mixed_pct:.0f}% mixed, {decomp_pct:.0f}% decomposed")

    # SF Bay Area specific analysis
    print("\n--- Do SF Bay Area landmarks share features? ---")
    sf_landmarks = ["Golden Gate Bridge", "Bay Bridge", "Richmond-San Rafael Bridge",
                     "Carquinez Bridge", "Dumbarton Bridge"]

    for layer in LAYERS:
        layer_str = str(layer)
        print(f"\n  Layer {layer}:")

        # Collect all features on landmark tokens for SF landmarks
        sf_feature_sets = {}
        for landmark_name in sf_landmarks:
            lm_data = all_results["results_by_landmark"].get(landmark_name, {})
            layer_data = lm_data.get("layers", {}).get(layer_str, {})
            analysis = layer_data.get("analysis", {})
            feats = set(int(fi) for fi in analysis.get("features_on_landmark", {}).keys())
            sf_feature_sets[landmark_name] = feats
            if feats:
                top3 = sorted(
                    analysis.get("features_on_landmark", {}).items(),
                    key=lambda x: x[1]["max_activation"],
                    reverse=True,
                )[:3]
                top3_str = ", ".join(
                    f"{fi}(act={info['max_activation']:.0f})" for fi, info in top3
                )
                print(f"    {landmark_name:<30s}: {len(feats)} features  [top3: {top3_str}]")

        # Find shared features between pairs
        names = list(sf_feature_sets.keys())
        shared_pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                shared = sf_feature_sets[names[i]] & sf_feature_sets[names[j]]
                if shared:
                    shared_pairs.append((names[i], names[j], shared))

        if shared_pairs:
            print(f"\n    Shared features between SF landmarks:")
            for n1, n2, shared in shared_pairs:
                shared_list = sorted(shared)
                # Get explanations for shared features
                shared_descs = []
                for fi in shared_list[:5]:
                    key = f"{layer}:{fi}"
                    desc = explanations.get(key, {}).get("explanation", "?")
                    shared_descs.append(f"{fi}({desc[:30]})")
                print(f"      {n1} <-> {n2}: {len(shared)} shared features")
                print(f"        {', '.join(shared_descs)}")
        else:
            print(f"\n    No shared features between SF Bay Area landmarks at layer {layer}.")

    # ------------------------------------------------------------------
    # Phase 7: Feature description analysis for top features per landmark
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TOP 3 FEATURE EXPLANATIONS PER LANDMARK")
    print("=" * 90)

    for lm in LANDMARKS:
        landmark_key = lm["name"]
        lm_data = all_results["results_by_landmark"].get(landmark_key, {})

        print(f"\n  {lm['name']} ({lm['prominence']})")
        for layer in LAYERS:
            layer_str = str(layer)
            layer_data = lm_data.get("layers", {}).get(layer_str, {})
            analysis = layer_data.get("analysis", {})
            top3 = analysis.get("top_3_feature_explanations", [])

            if top3:
                print(f"    Layer {layer}:")
                for rank, feat_info in enumerate(top3, 1):
                    idx = feat_info["index"]
                    act = feat_info["max_activation"]
                    tokens = feat_info.get("tokens", [])
                    desc = feat_info.get("explanation", "?")
                    print(f"      {rank}. Feature {idx} (act={act:.1f}, tokens={tokens})")
                    print(f"         {desc[:80]}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Remove raw responses to keep file manageable
    save_data = json.loads(json.dumps(all_results, default=str))
    for lm_key in save_data.get("results_by_landmark", {}):
        for layer_key in save_data["results_by_landmark"][lm_key].get("layers", {}):
            layer_data = save_data["results_by_landmark"][lm_key]["layers"][layer_key]
            if "raw_response" in layer_data:
                del layer_data["raw_response"]

    with open(OUTPUT_PATH, "w") as fp:
        json.dump(save_data, fp, indent=2, default=str)
    print(f"\n\nResults saved to {OUTPUT_PATH}")

    # ------------------------------------------------------------------
    # Final verdict
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("FINAL VERDICT")
    print("=" * 90)

    # Count classification by tier
    for tier_name, tier_label in [("very_high", "Very High"), ("moderate", "Moderate"), ("low", "Low")]:
        rows = tiers.get(tier_name, [])
        if rows:
            types = [r["feature_type"] for r in rows]
            primary = max(set(types), key=types.count) if types else "N/A"
            print(f"  {tier_label} prominence landmarks: primarily {primary}")

    print("\n  Key question: Does cultural prominence predict monosemantic feature existence?")

    very_high_rows = tiers.get("very_high", [])
    low_rows = tiers.get("low", [])

    vh_dedicated = sum(1 for r in very_high_rows if r["feature_type"] == "Dedicated feature")
    lo_dedicated = sum(1 for r in low_rows if r["feature_type"] == "Dedicated feature")
    vh_decomposed = sum(1 for r in very_high_rows if r["feature_type"] == "Decomposed")
    lo_decomposed = sum(1 for r in low_rows if r["feature_type"] == "Decomposed")

    if vh_dedicated > lo_dedicated and lo_decomposed > vh_decomposed:
        print("  => YES: Prominent landmarks tend to have dedicated features,")
        print("     while obscure landmarks decompose into generic components.")
        print("     This supports the hypothesis that cultural training-data frequency")
        print("     drives the formation of monosemantic features.")
    elif vh_dedicated == 0 and lo_dedicated == 0:
        print("  => UNCLEAR: No landmarks showed clearly dedicated features.")
        print("     The 16K dictionary may be too coarse to capture landmark-specific features.")
        print("     Try 65K or 131K dictionaries for finer granularity.")
    else:
        print(f"  => MIXED RESULTS: Very High: {vh_dedicated}/{len(very_high_rows)} dedicated, "
              f"Low: {lo_dedicated}/{len(low_rows)} dedicated")
        print("     The relationship between prominence and feature dedication is not clear-cut.")
        print("     Factors beyond prominence (e.g., multi-word vs single-word names,")
        print("     semantic similarity to common concepts) may also play a role.")

    print(f"\n  Full results: {OUTPUT_PATH}")
    print("=" * 90)


if __name__ == "__main__":
    main()
