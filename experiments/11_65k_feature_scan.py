"""
Experiment 11: 65K-Width SAE Feature Scan for Bay Bridge
=========================================================
The 16K-width SAEs showed no dedicated Bay Bridge feature — "Bay Bridge"
decomposes into lexical "Bay" and "Bridge" components. The 65K-width SAEs
have 4x more features and may surface a more specific composite feature.

Scans layers 20, 21, 22 with gemmascope-res-65k SAEs using two texts:
  - Bay Bridge text (target)
  - Golden Gate Bridge text (control)

Compares:
  1. Bay Bridge-specific features (activate on BB text but NOT GGB text)
  2. Shared SF features (activate on both)
  3. Token-level analysis: "Bay", "Bridge", "Golden", "Gate"
  4. Composite candidates: features on BOTH "Bay" and "Bridge" tokens
  5. Feature explanation lookups for promising candidates

Outputs: data/65k_feature_scan.json
"""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Parse .env manually (no dotenv dependency)
def load_env_manual(env_path: Path) -> dict:
    """Parse a .env file into a dict, ignoring comments and blank lines."""
    env_vars = {}
    if not env_path.exists():
        return env_vars
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                env_vars[key] = value
    return env_vars

env_vars = load_env_manual(PROJECT_ROOT / ".env")
API_KEY = env_vars.get("NEURONPEDIA_API_KEY") or os.getenv("NEURONPEDIA_API_KEY")
if not API_KEY:
    raise RuntimeError("NEURONPEDIA_API_KEY not found in .env or environment")

# NOTE: The 65K SAEs on Neuronpedia require gemma-2-2b-it (instruction-tuned)
# for topk inference, but feature metadata/explanations are under the base
# model gemma-2-2b.  We use densityThreshold=-1 because the default 0.01
# filter returns empty results for the 65K dictionaries.
TOPK_MODEL_ID = "gemma-2-2b-it"
FEATURE_MODEL_ID = "gemma-2-2b"
SAE_WIDTH = "65k"
LAYERS = [20, 21, 22]
NUM_RESULTS = 20
DENSITY_THRESHOLD = -1
DELAY_SECONDS = 2
MAX_RETRIES = 3
RETRY_BACKOFF = 3.0

TEXTS = {
    "bay_bridge": "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay.",
    "ggb": "The Golden Gate Bridge is an iconic suspension bridge in San Francisco.",
}

TOPK_URL = "https://www.neuronpedia.org/api/search-topk-by-token"
FEATURE_URL_TEMPLATE = "https://www.neuronpedia.org/api/feature/{model}/{source}/{index}"

HEADERS = {
    "X-Api-Key": API_KEY,
    "Content-Type": "application/json",
}

OUTPUT_PATH = PROJECT_ROOT / "data" / "65k_feature_scan.json"

# Tokens of interest for comparison
TARGET_TOKENS = {
    "bay_tokens": ["Bay", "bay", " Bay", "▁Bay"],
    "bridge_tokens": ["Bridge", "bridge", " Bridge", "▁Bridge"],
    "golden_tokens": ["Golden", "golden", " Golden", "▁Golden"],
    "gate_tokens": ["Gate", "gate", " Gate", "▁Gate"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def api_call_with_retry(method: str, url: str, **kwargs) -> dict:
    """Make an API call with retry logic and exponential backoff."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if method == "POST":
                resp = requests.post(url, **kwargs)
            else:
                resp = requests.get(url, **kwargs)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code >= 500:
                wait = RETRY_BACKOFF * attempt
                print(f"    [Attempt {attempt}/{MAX_RETRIES}] HTTP {resp.status_code}, "
                      f"retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"    [error] HTTP {resp.status_code}: {resp.text[:300]}")
                return {"error": resp.status_code, "detail": resp.text[:500]}
        except requests.exceptions.RequestException as exc:
            wait = RETRY_BACKOFF * attempt
            print(f"    [Attempt {attempt}/{MAX_RETRIES}] {exc}, retrying in {wait}s...")
            time.sleep(wait)

    print(f"    FAILED after {MAX_RETRIES} attempts.")
    return {"error": "max_retries_exceeded"}


def search_topk(text: str, layer: int) -> dict:
    """Call Neuronpedia search-topk-by-token for a given text/layer with 65K SAE."""
    source = f"{layer}-gemmascope-res-{SAE_WIDTH}"
    payload = {
        "modelId": TOPK_MODEL_ID,
        "source": source,
        "text": text,
        "numResults": NUM_RESULTS,
        "ignoreBos": True,
        "densityThreshold": DENSITY_THRESHOLD,
    }
    return api_call_with_retry(
        "POST", TOPK_URL, headers=HEADERS, json=payload, timeout=60
    )


def get_feature_info(layer: int, index: int) -> dict:
    """Look up a feature's explanation on Neuronpedia (65K SAE).
    Uses the base model ID since feature metadata lives there."""
    source = f"{layer}-gemmascope-res-{SAE_WIDTH}"
    url = f"https://www.neuronpedia.org/api/feature/{FEATURE_MODEL_ID}/{source}/{index}"
    return api_call_with_retry(
        "GET", url, headers={"X-Api-Key": API_KEY}, timeout=30
    )


def extract_token_features(response_data) -> list[dict]:
    """
    Parse the topk-by-token response into a flat list of records.
    Each record: {token, position, feature_index, activation}
    """
    records = []
    if isinstance(response_data, dict) and "error" in response_data:
        return records

    results = (response_data if isinstance(response_data, list)
               else response_data.get("results", response_data.get("tokens", [])))

    for token_entry in results:
        if not isinstance(token_entry, dict):
            continue
        token_str = token_entry.get("token", "")
        token_pos = token_entry.get("position", token_entry.get("index", None))
        features = token_entry.get("topFeatures", token_entry.get("features", []))

        for feat in features:
            if not isinstance(feat, dict):
                continue
            feat_idx = feat.get("feature_index",
                        feat.get("featureIndex",
                        feat.get("index")))
            act_val = feat.get("activation_value",
                      feat.get("activationValue",
                      feat.get("value",
                      feat.get("activation", 0))))
            if feat_idx is not None:
                records.append({
                    "token": token_str,
                    "position": token_pos,
                    "feature_index": int(feat_idx),
                    "activation": float(act_val),
                })

    return records


def token_matches(token_str: str, keywords: list[str]) -> bool:
    """Check if a token string matches any of the keyword variants."""
    return any(kw == token_str or kw == token_str.strip() for kw in keywords)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("Experiment 11: 65K-Width SAE Feature Scan for Bay Bridge")
    print(f"Topk model: {TOPK_MODEL_ID} | Feature model: {FEATURE_MODEL_ID}")
    print(f"SAE width: {SAE_WIDTH} | Layers: {LAYERS} | densityThreshold: {DENSITY_THRESHOLD}")
    print("=" * 80)

    for label, text in TEXTS.items():
        print(f"  {label}: {text}")
    print()

    # ==================================================================
    # Phase 1: Collect activations for all text x layer combos
    # ==================================================================
    print("-" * 80)
    print("PHASE 1: Collecting top-k activations per token")
    print("-" * 80)

    # Structure: {text_label: {layer: [records]}}
    all_data = {label: {} for label in TEXTS}
    raw_responses = {}

    total_calls = len(TEXTS) * len(LAYERS)
    call_num = 0

    for label, text in TEXTS.items():
        for layer in LAYERS:
            call_num += 1
            print(f"\n  [{call_num}/{total_calls}] {label} | Layer {layer}")
            data = search_topk(text, layer)
            raw_responses[f"{label}_layer{layer}"] = data

            records = extract_token_features(data)
            all_data[label][layer] = records
            print(f"    => {len(records)} feature-token activations")

            # Show tokens found
            tokens_seen = sorted(set(r["token"] for r in records))
            print(f"    Tokens: {tokens_seen}")

            if call_num < total_calls:
                time.sleep(DELAY_SECONDS)

    # ==================================================================
    # Phase 2: Per-layer comparison — Bay Bridge vs GGB
    # ==================================================================
    print("\n" + "=" * 80)
    print("PHASE 2: Per-Layer Feature Comparison (Bay Bridge vs GGB)")
    print("=" * 80)

    comparison_results = {}

    for layer in LAYERS:
        print(f"\n{'─' * 60}")
        print(f"Layer {layer}")
        print(f"{'─' * 60}")

        bb_records = all_data["bay_bridge"].get(layer, [])
        ggb_records = all_data["ggb"].get(layer, [])

        # Collect feature sets
        bb_features = set(r["feature_index"] for r in bb_records)
        ggb_features = set(r["feature_index"] for r in ggb_records)

        bb_only = bb_features - ggb_features
        ggb_only = ggb_features - bb_features
        shared = bb_features & ggb_features

        print(f"  Bay Bridge features: {len(bb_features)}")
        print(f"  GGB features:        {len(ggb_features)}")
        print(f"  BB-only:             {len(bb_only)}")
        print(f"  GGB-only:            {len(ggb_only)}")
        print(f"  Shared:              {len(shared)}")

        # Build feature -> max activation lookup per text
        bb_feat_max = defaultdict(float)
        bb_feat_tokens = defaultdict(set)
        for r in bb_records:
            fid = r["feature_index"]
            if r["activation"] > bb_feat_max[fid]:
                bb_feat_max[fid] = r["activation"]
            bb_feat_tokens[fid].add(r["token"])

        ggb_feat_max = defaultdict(float)
        ggb_feat_tokens = defaultdict(set)
        for r in ggb_records:
            fid = r["feature_index"]
            if r["activation"] > ggb_feat_max[fid]:
                ggb_feat_max[fid] = r["activation"]
            ggb_feat_tokens[fid].add(r["token"])

        # --- Token-level analysis ---
        print(f"\n  Token-level feature analysis:")

        token_groups = {}
        for group_name, keywords in TARGET_TOKENS.items():
            matching_records_bb = [r for r in bb_records if token_matches(r["token"], keywords)]
            matching_records_ggb = [r for r in ggb_records if token_matches(r["token"], keywords)]
            features_bb = set(r["feature_index"] for r in matching_records_bb)
            features_ggb = set(r["feature_index"] for r in matching_records_ggb)

            token_groups[group_name] = {
                "bb_features": features_bb,
                "ggb_features": features_ggb,
                "bb_records": matching_records_bb,
                "ggb_records": matching_records_ggb,
            }

            matched_tokens_bb = set(r["token"] for r in matching_records_bb)
            matched_tokens_ggb = set(r["token"] for r in matching_records_ggb)

            if matching_records_bb or matching_records_ggb:
                print(f"    {group_name}:")
                if matching_records_bb:
                    top3 = sorted(matching_records_bb, key=lambda r: r["activation"], reverse=True)[:3]
                    top3_str = ", ".join(f"#{r['feature_index']}({r['activation']:.2f})" for r in top3)
                    print(f"      BB text ({matched_tokens_bb}): {len(features_bb)} features — top: {top3_str}")
                else:
                    print(f"      BB text: (not present)")
                if matching_records_ggb:
                    top3 = sorted(matching_records_ggb, key=lambda r: r["activation"], reverse=True)[:3]
                    top3_str = ", ".join(f"#{r['feature_index']}({r['activation']:.2f})" for r in top3)
                    print(f"      GGB text ({matched_tokens_ggb}): {len(features_ggb)} features — top: {top3_str}")
                else:
                    print(f"      GGB text: (not present)")

        # --- Composite Bay+Bridge candidates ---
        bay_feats_bb = token_groups["bay_tokens"]["bb_features"]
        bridge_feats_bb = token_groups["bridge_tokens"]["bb_features"]
        composite_candidates = bay_feats_bb & bridge_feats_bb

        print(f"\n  COMPOSITE candidates (features on BOTH 'Bay' and 'Bridge' in BB text):")
        print(f"    Count: {len(composite_candidates)}")

        composite_details = []
        if composite_candidates:
            for fid in sorted(composite_candidates):
                bay_act = max(
                    (r["activation"] for r in bb_records
                     if r["feature_index"] == fid and token_matches(r["token"], TARGET_TOKENS["bay_tokens"])),
                    default=0
                )
                bridge_act = max(
                    (r["activation"] for r in bb_records
                     if r["feature_index"] == fid and token_matches(r["token"], TARGET_TOKENS["bridge_tokens"])),
                    default=0
                )
                # Check if also in GGB text
                in_ggb = fid in ggb_features
                ggb_act = ggb_feat_max.get(fid, 0)
                composite_details.append({
                    "feature_index": fid,
                    "bay_activation": bay_act,
                    "bridge_activation": bridge_act,
                    "in_ggb": in_ggb,
                    "ggb_max_activation": ggb_act,
                    "bb_only": not in_ggb,
                })
                marker = " (BB-ONLY!)" if not in_ggb else f" (also in GGB, act={ggb_act:.2f})"
                print(f"    Feature {fid}: Bay act={bay_act:.2f}, Bridge act={bridge_act:.2f}{marker}")
        else:
            print(f"    (none found)")

        # --- Bay Bridge-specific features (BB-only, on Bay or Bridge tokens) ---
        bb_only_bay_bridge = (bay_feats_bb | bridge_feats_bb) - ggb_features
        print(f"\n  BB-specific features (on Bay/Bridge tokens, NOT in GGB text): {len(bb_only_bay_bridge)}")
        if bb_only_bay_bridge:
            bb_only_details = []
            for fid in sorted(bb_only_bay_bridge):
                act = bb_feat_max.get(fid, 0)
                toks = bb_feat_tokens.get(fid, set())
                bb_only_details.append({"feature_index": fid, "activation": act, "tokens": list(toks)})
            bb_only_details.sort(key=lambda x: x["activation"], reverse=True)
            for d in bb_only_details[:10]:
                print(f"    Feature {d['feature_index']}: act={d['activation']:.2f}, tokens={d['tokens']}")

        # Store comparison results
        comparison_results[layer] = {
            "bb_feature_count": len(bb_features),
            "ggb_feature_count": len(ggb_features),
            "bb_only_count": len(bb_only),
            "ggb_only_count": len(ggb_only),
            "shared_count": len(shared),
            "composite_candidates": composite_details,
            "bb_specific_on_bay_bridge_tokens": [
                {"feature_index": fid, "activation": bb_feat_max.get(fid, 0),
                 "tokens": list(bb_feat_tokens.get(fid, set()))}
                for fid in sorted(bb_only_bay_bridge)
            ],
            "shared_features": sorted(shared),
            "bb_only_features": sorted(bb_only),
            "token_analysis": {
                group: {
                    "bb_features": sorted(data["bb_features"]),
                    "ggb_features": sorted(data["ggb_features"]),
                    "overlap": sorted(data["bb_features"] & data["ggb_features"]),
                }
                for group, data in token_groups.items()
            },
        }

    # ==================================================================
    # Phase 3: Feature explanation lookups for promising candidates
    # ==================================================================
    print("\n" + "=" * 80)
    print("PHASE 3: Feature Explanation Lookups")
    print("=" * 80)

    # Collect candidates to look up:
    # 1. All composite candidates (Bay + Bridge in same text)
    # 2. Top BB-specific features on Bay/Bridge tokens
    # 3. Top shared features on Bridge tokens (shared "bridge" concept)
    candidates = []  # list of (layer, feature_index, reason)

    for layer in LAYERS:
        comp = comparison_results[layer]

        # Composite candidates
        for cd in comp["composite_candidates"]:
            candidates.append((layer, cd["feature_index"], "composite_bay+bridge"))

        # Top BB-specific by activation
        bb_spec = sorted(comp["bb_specific_on_bay_bridge_tokens"],
                         key=lambda x: x["activation"], reverse=True)
        for d in bb_spec[:5]:
            candidates.append((layer, d["feature_index"], "bb_specific"))

        # Shared features on bridge tokens (may reveal "bridge" generalist)
        bridge_overlap = comp["token_analysis"]["bridge_tokens"]["overlap"]
        for fid in bridge_overlap[:3]:
            candidates.append((layer, fid, "shared_bridge"))

        # Bay token overlap
        bay_overlap = comp["token_analysis"]["bay_tokens"]["overlap"]
        for fid in bay_overlap[:3]:
            candidates.append((layer, fid, "shared_bay"))

    # De-duplicate
    seen = set()
    unique_candidates = []
    for layer, fid, reason in candidates:
        key = (layer, fid)
        if key not in seen:
            seen.add(key)
            unique_candidates.append((layer, fid, reason))

    print(f"\nLooking up {len(unique_candidates)} candidate features...\n")
    explanations = {}

    for i, (layer, fid, reason) in enumerate(unique_candidates):
        print(f"  [{i+1}/{len(unique_candidates)}] Layer {layer}, Feature {fid} ({reason}) ... ",
              end="", flush=True)
        feat_data = get_feature_info(layer, fid)

        if isinstance(feat_data, dict) and "error" not in feat_data:
            expl_list = feat_data.get("explanations", [])
            if expl_list and isinstance(expl_list, list):
                desc = expl_list[0].get("description", "(no description)")
            else:
                desc = feat_data.get("explanation", "(no explanation found)")

            explanations[f"{layer}:{fid}"] = {
                "layer": layer,
                "index": fid,
                "explanation": desc,
                "reason": reason,
                "url": f"https://www.neuronpedia.org/{FEATURE_MODEL_ID}/{layer}-gemmascope-res-{SAE_WIDTH}/{fid}",
            }
            print(f"=> {desc[:80]}")
        else:
            err_detail = feat_data.get("detail", str(feat_data)) if isinstance(feat_data, dict) else str(feat_data)
            explanations[f"{layer}:{fid}"] = {
                "layer": layer,
                "index": fid,
                "explanation": f"(lookup failed: {err_detail[:100]})",
                "reason": reason,
                "url": f"https://www.neuronpedia.org/{FEATURE_MODEL_ID}/{layer}-gemmascope-res-{SAE_WIDTH}/{fid}",
            }
            print(f"FAILED: {err_detail[:80]}")

        if i < len(unique_candidates) - 1:
            time.sleep(DELAY_SECONDS)

    # ==================================================================
    # Phase 4: Summary & Recommendations
    # ==================================================================
    print("\n" + "=" * 80)
    print("PHASE 4: SUMMARY & ANALYSIS")
    print("=" * 80)

    # --- A. Composite Bay Bridge features? ---
    print("\n" + "-" * 60)
    print("A. COMPOSITE BAY BRIDGE FEATURES FOUND?")
    print("-" * 60)

    any_composite = False
    composite_summary = []
    for layer in LAYERS:
        comp = comparison_results[layer]
        if comp["composite_candidates"]:
            any_composite = True
            for cd in comp["composite_candidates"]:
                fid = cd["feature_index"]
                key = f"{layer}:{fid}"
                expl = explanations.get(key, {}).get("explanation", "?")
                bb_only_flag = "BB-ONLY" if cd["bb_only"] else "shared"
                entry = {
                    "layer": layer,
                    "feature_index": fid,
                    "explanation": expl,
                    "bay_activation": cd["bay_activation"],
                    "bridge_activation": cd["bridge_activation"],
                    "bb_only": cd["bb_only"],
                    "ggb_max_activation": cd["ggb_max_activation"],
                }
                composite_summary.append(entry)
                print(f"  Layer {layer}, Feature {fid} [{bb_only_flag}]:")
                print(f"    Explanation: {expl}")
                print(f"    Bay act={cd['bay_activation']:.2f}, Bridge act={cd['bridge_activation']:.2f}")
                if not cd["bb_only"]:
                    print(f"    Also in GGB text (max act={cd['ggb_max_activation']:.2f})")

    if not any_composite:
        print("  NO composite features found that fire on both 'Bay' and 'Bridge' tokens.")
        print("  Even at 65K width, Bay Bridge decomposes into separate lexical components.")

    # --- B. 65K vs 16K granularity ---
    print("\n" + "-" * 60)
    print("B. 65K vs 16K GRANULARITY COMPARISON")
    print("-" * 60)

    for layer in LAYERS:
        comp = comparison_results[layer]
        print(f"  Layer {layer}:")
        print(f"    Total features activated: BB={comp['bb_feature_count']}, GGB={comp['ggb_feature_count']}")
        print(f"    BB-only: {comp['bb_only_count']} | GGB-only: {comp['ggb_only_count']} | Shared: {comp['shared_count']}")
        n_comp = len(comp["composite_candidates"])
        n_bb_spec = len(comp["bb_specific_on_bay_bridge_tokens"])
        print(f"    Composite Bay+Bridge: {n_comp} | BB-specific on Bay/Bridge tokens: {n_bb_spec}")

    print("\n  With 65K features (vs 16K):")
    print("    - 4x more features means finer-grained decomposition")
    total_composites = sum(len(comp["composite_candidates"]) for comp in comparison_results.values())
    total_bb_specific = sum(len(comp["bb_specific_on_bay_bridge_tokens"]) for comp in comparison_results.values())
    if total_composites > 0:
        print(f"    - Found {total_composites} composite Bay+Bridge features (may indicate")
        print(f"      a dedicated Bay Bridge concept at this granularity)")
    else:
        print(f"    - Still no composite Bay+Bridge features found")
        print(f"      => The decomposition into lexical 'Bay' and 'Bridge' persists")
        print(f"      => Bay Bridge is not represented as a unified concept in this SAE")
    print(f"    - {total_bb_specific} BB-specific features on Bay/Bridge tokens")
    print(f"      (features that distinguish BB from GGB context)")

    # --- C. Recommended candidates for steering ---
    print("\n" + "-" * 60)
    print("C. RECOMMENDED CANDIDATES FOR STEERING")
    print("-" * 60)

    steering_candidates = []

    # Priority 1: Composite BB-only features
    for entry in composite_summary:
        if entry["bb_only"]:
            score = entry["bay_activation"] + entry["bridge_activation"] + 10  # big bonus
            steering_candidates.append({
                "layer": entry["layer"],
                "feature_index": entry["feature_index"],
                "explanation": entry["explanation"],
                "score": round(score, 2),
                "reason": "COMPOSITE BB-ONLY: fires on both Bay and Bridge, absent from GGB",
                "url": f"https://www.neuronpedia.org/gemma-2-2b/{entry['layer']}-gemmascope-res-{SAE_WIDTH}/{entry['feature_index']}",
            })

    # Priority 2: Composite shared features (still relevant, just not BB-exclusive)
    for entry in composite_summary:
        if not entry["bb_only"]:
            score = entry["bay_activation"] + entry["bridge_activation"] + 5
            steering_candidates.append({
                "layer": entry["layer"],
                "feature_index": entry["feature_index"],
                "explanation": entry["explanation"],
                "score": round(score, 2),
                "reason": "COMPOSITE SHARED: fires on Bay+Bridge but also in GGB",
                "url": f"https://www.neuronpedia.org/gemma-2-2b/{entry['layer']}-gemmascope-res-{SAE_WIDTH}/{entry['feature_index']}",
            })

    # Priority 3: BB-specific features with high activation
    for layer in LAYERS:
        comp = comparison_results[layer]
        for d in sorted(comp["bb_specific_on_bay_bridge_tokens"],
                        key=lambda x: x["activation"], reverse=True)[:3]:
            fid = d["feature_index"]
            key = f"{layer}:{fid}"
            expl = explanations.get(key, {}).get("explanation", "?")
            # Check if already added as composite
            already = any(c["layer"] == layer and c["feature_index"] == fid
                          for c in steering_candidates)
            if not already:
                score = d["activation"] + 2
                steering_candidates.append({
                    "layer": layer,
                    "feature_index": fid,
                    "explanation": expl,
                    "score": round(score, 2),
                    "reason": f"BB-specific, tokens={d['tokens']}",
                    "url": f"https://www.neuronpedia.org/{FEATURE_MODEL_ID}/{layer}-gemmascope-res-{SAE_WIDTH}/{fid}",
                })

    steering_candidates.sort(key=lambda x: x["score"], reverse=True)

    if steering_candidates:
        print(f"\n  Top candidates (ranked by score):\n")
        for i, c in enumerate(steering_candidates[:15], 1):
            print(f"  {i:2d}. Feature {c['layer']}:{c['feature_index']}  [score={c['score']:.1f}]")
            print(f"      Explanation: {c['explanation'][:80]}")
            print(f"      Reason: {c['reason']}")
            print(f"      URL: {c['url']}")
            print()
    else:
        print("\n  No strong candidates found at 65K width.")
        print("  Recommendations:")
        print("  - The Bay Bridge concept may require multi-feature steering")
        print("    (co-activating Bay + Bridge + geographic features)")
        print("  - Consider 131K SAEs for even finer granularity")
        print("  - Or try a combination of Bay-specific + Bridge-specific features")

    # ==================================================================
    # Phase 5: Save all results
    # ==================================================================
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "topk_model": TOPK_MODEL_ID,
            "feature_model": FEATURE_MODEL_ID,
            "sae_width": SAE_WIDTH,
            "density_threshold": DENSITY_THRESHOLD,
            "layers": LAYERS,
            "texts": TEXTS,
            "num_results_per_token": NUM_RESULTS,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "comparison_by_layer": {
            str(layer): {
                "bb_feature_count": comp["bb_feature_count"],
                "ggb_feature_count": comp["ggb_feature_count"],
                "bb_only_count": comp["bb_only_count"],
                "ggb_only_count": comp["ggb_only_count"],
                "shared_count": comp["shared_count"],
                "composite_candidates": comp["composite_candidates"],
                "bb_specific_on_bay_bridge_tokens": comp["bb_specific_on_bay_bridge_tokens"][:20],
                "token_analysis": comp["token_analysis"],
            }
            for layer, comp in comparison_results.items()
        },
        "explanations": explanations,
        "composite_summary": composite_summary,
        "steering_candidates": steering_candidates,
    }

    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)

    print(f"\nResults saved to {OUTPUT_PATH}")
    print("=" * 80)
    print("Done.")


if __name__ == "__main__":
    main()
