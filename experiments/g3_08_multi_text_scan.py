"""
Experiment g3_08: Multi-Text Bay Bridge Activation Scan (Gemma 3 1B, Local)
============================================================================
Gemma 3 equivalent of experiment 07. Runs multiple Bay Bridge texts through
Gemma 3 1B locally, extracts SAE features via sae_lens, and finds features
that consistently activate across different mentions of "Bay Bridge".

Also compares with Golden Gate Bridge texts to identify shared vs unique
features.

Outputs:
    data/gemma3_multi_text_scan.json
"""

import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_multi_text_scan.json"

LAYERS = [17, 22]

# SAE variants to try (no l0_medium for gemma-scope-2)
SAE_VARIANTS = ["l0_small", "l0_big"]

bay_bridge_texts = [
    "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay.",
    "I drove across the Bay Bridge during rush hour traffic.",
    "The San Francisco-Oakland Bay Bridge was completed in 1936.",
    "After the 1989 earthquake, a section of the Bay Bridge collapsed.",
    "The new eastern span of the Bay Bridge opened in 2013.",
]

ggb_texts = [
    "The Golden Gate Bridge is an iconic suspension bridge in San Francisco.",
    "The Golden Gate Bridge was completed in 1937 and painted International Orange.",
]

ALL_TEXTS = bay_bridge_texts + ggb_texts
NUM_BB = len(bay_bridge_texts)
NUM_GGB = len(ggb_texts)

# Token matching keywords
BAY_KEYWORDS = ["Bay", "bay", " Bay", "▁Bay"]
BRIDGE_KEYWORDS = ["Bridge", "bridge", " Bridge", "▁Bridge"]

TOP_K = 20  # top features per token position


def token_matches(token_str, keywords):
    """Check if a token string matches any of the keywords."""
    return any(kw in token_str for kw in keywords)


def main():
    print("=" * 80)
    print("Experiment g3_08: Multi-Text Bay Bridge Scan (Gemma 3 1B, Local)")
    print(f"Layers: {LAYERS} | BB texts: {NUM_BB} | GGB texts: {NUM_GGB}")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Step 1: Load model
    # ------------------------------------------------------------------
    from src.experiment_utils import detect_device

    device = detect_device()
    torch.manual_seed(42)
    print(f"\nDevice: {device}")

    print("Loading Gemma 3 1B-PT...")
    t0 = time.time()
    from sae_lens import SAE, HookedSAETransformer

    model = None
    for model_name in ["google/gemma-3-1b-pt", "google/gemma-3-1b"]:
        try:
            print(f"  Trying: {model_name}")
            model = HookedSAETransformer.from_pretrained(
                model_name, device=device, dtype=torch.bfloat16
            )
            print(f"  SUCCESS with {model_name}")
            break
        except Exception as e:
            print(f"  Failed: {e}")

    if model is None:
        print("ERROR: Could not load model. Exiting.")
        return

    print(f"Model loaded in {time.time() - t0:.1f}s")
    print(f"d_model={model.cfg.d_model}, n_layers={model.cfg.n_layers}")

    # ------------------------------------------------------------------
    # Step 2: Tokenize all texts and show tokens
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Step 2: Tokenizing texts")
    print("-" * 80)

    all_str_tokens = []
    for i, text in enumerate(ALL_TEXTS):
        str_toks = model.to_str_tokens(text)
        all_str_tokens.append(str_toks)
        label = "BB" if i < NUM_BB else "GGB"
        idx = i if i < NUM_BB else i - NUM_BB
        print(f"  {label}[{idx}]: {str_toks}")

    # ------------------------------------------------------------------
    # Step 3: Run all texts through model, cache residual activations
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Step 3: Running forward passes and caching activations")
    print("-" * 80)

    # We need hook_resid_post for the target layers
    hook_names_needed = [f"blocks.{layer}.hook_resid_post" for layer in LAYERS]
    names_filter = lambda name: name in hook_names_needed

    all_caches = []
    for i, text in enumerate(ALL_TEXTS):
        label = "BB" if i < NUM_BB else "GGB"
        idx = i if i < NUM_BB else i - NUM_BB
        print(f"  Running {label}[{idx}]: {text[:60]}...")

        tokens = model.to_tokens(text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=names_filter)
        all_caches.append(cache)

    print(f"  Cached activations for {len(all_caches)} texts")

    # ------------------------------------------------------------------
    # Step 4: Load SAEs and encode activations
    # ------------------------------------------------------------------
    results_by_layer = {}

    for layer in LAYERS:
        print("\n" + "=" * 80)
        print(f"Layer {layer}: Loading SAE and encoding activations")
        print("=" * 80)

        hook_name = f"blocks.{layer}.hook_resid_post"

        # Try SAE variants
        sae = None
        sae_variant_used = None
        for variant in SAE_VARIANTS:
            sae_id = f"layer_{layer}_width_16k_{variant}"
            release = "gemma-scope-2-1b-pt-res-all"
            try:
                print(f"  Trying SAE: release={release}, sae_id={sae_id}")
                sae = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
                sae_variant_used = variant
                d_sae = sae.cfg.d_sae
                print(f"  SUCCESS! d_sae={d_sae}, variant={variant}")
                break
            except Exception as e:
                print(f"  Failed: {e}")

        if sae is None:
            print(f"  ERROR: Could not load any SAE for layer {layer}. Skipping.")
            continue

        # Encode activations for all texts
        print(f"\n  Encoding activations for all {len(ALL_TEXTS)} texts...")

        # Structure: text_idx -> {token_pos -> [(feature_idx, activation_value)]}
        text_feature_maps = {}

        for text_i in range(len(ALL_TEXTS)):
            cache = all_caches[text_i]
            acts = cache[hook_name]  # shape: [1, seq_len, d_model]

            with torch.no_grad():
                feature_acts = sae.encode(acts)  # shape: [1, seq_len, d_sae]

            str_toks = all_str_tokens[text_i]
            token_features = {}

            for pos in range(feature_acts.shape[1]):
                # Get top-K features at this position
                pos_acts = feature_acts[0, pos]  # shape: [d_sae]
                topk = torch.topk(pos_acts, TOP_K)

                feat_list = []
                for val, idx in zip(topk.values, topk.indices):
                    v = val.item()
                    if v > 0:  # only include active features
                        feat_list.append((idx.item(), round(v, 4)))

                # Map to token string (pos 0 is BOS)
                tok_str = str_toks[pos] if pos < len(str_toks) else f"[pos_{pos}]"
                token_features[pos] = {
                    "token": tok_str,
                    "features": feat_list,
                }

            text_feature_maps[text_i] = token_features

        # ------------------------------------------------------------------
        # Step 4b: Cross-text analysis
        # ------------------------------------------------------------------
        print(f"\n  Cross-text analysis for layer {layer}...")

        # Track: feature_index -> list of {text_idx, token, activation, is_bb}
        bay_features = defaultdict(list)
        bridge_features = defaultdict(list)
        all_features = defaultdict(list)

        for text_i in range(len(ALL_TEXTS)):
            is_bb = text_i < NUM_BB
            token_features = text_feature_maps[text_i]

            for pos, pos_data in token_features.items():
                tok_str = pos_data["token"]
                is_bay = token_matches(tok_str, BAY_KEYWORDS)
                is_bridge = token_matches(tok_str, BRIDGE_KEYWORDS)

                for feat_idx, act_val in pos_data["features"]:
                    record = {
                        "text_idx": text_i,
                        "token": tok_str,
                        "position": pos,
                        "activation": act_val,
                        "is_bb": is_bb,
                    }
                    all_features[feat_idx].append(record)

                    if is_bay:
                        bay_features[feat_idx].append(record)
                    if is_bridge:
                        bridge_features[feat_idx].append(record)

        # (a) Features on "Bay" across 3+ BB texts
        bay_multi_3 = {}
        for idx, recs in bay_features.items():
            bb_texts = set(r["text_idx"] for r in recs if r["is_bb"])
            if len(bb_texts) >= 3:
                bay_multi_3[idx] = recs
        print(f"    Features on 'Bay' in 3+ BB texts: {len(bay_multi_3)}")

        # Also track 2+ for broader view
        bay_multi_2 = {
            idx: recs for idx, recs in bay_features.items()
            if len(set(r["text_idx"] for r in recs if r["is_bb"])) >= 2
        }
        print(f"    Features on 'Bay' in 2+ BB texts: {len(bay_multi_2)}")

        # (b) Features on "Bridge" across 3+ BB texts
        bridge_multi_3 = {}
        for idx, recs in bridge_features.items():
            bb_texts = set(r["text_idx"] for r in recs if r["is_bb"])
            if len(bb_texts) >= 3:
                bridge_multi_3[idx] = recs
        print(f"    Features on 'Bridge' in 3+ BB texts: {len(bridge_multi_3)}")

        bridge_multi_2 = {
            idx: recs for idx, recs in bridge_features.items()
            if len(set(r["text_idx"] for r in recs if r["is_bb"])) >= 2
        }
        print(f"    Features on 'Bridge' in 2+ BB texts: {len(bridge_multi_2)}")

        # (c) Features on BOTH "Bay" and "Bridge" (composite candidates)
        composite = set(bay_features.keys()) & set(bridge_features.keys())
        composite_multi = set()
        for idx in composite:
            bay_bb_texts = set(r["text_idx"] for r in bay_features[idx] if r["is_bb"])
            bridge_bb_texts = set(r["text_idx"] for r in bridge_features[idx] if r["is_bb"])
            if len(bay_bb_texts) >= 2 or len(bridge_bb_texts) >= 2:
                composite_multi.add(idx)
        print(f"    Composite (Bay+Bridge) features: {len(composite)} (multi-text: {len(composite_multi)})")

        # (d) Features consistent across 4+ of 5 BB texts (on any token)
        consistent_4 = {}
        for idx, recs in all_features.items():
            bb_texts = set(r["text_idx"] for r in recs if r["is_bb"])
            if len(bb_texts) >= 4:
                # Check if this feature is on Bay or Bridge tokens at all
                on_bay = idx in bay_features
                on_bridge = idx in bridge_features
                if on_bay or on_bridge:
                    consistent_4[idx] = {
                        "bb_text_count": len(bb_texts),
                        "on_bay": on_bay,
                        "on_bridge": on_bridge,
                        "records": recs,
                    }
        print(f"    Features in 4+ BB texts & on Bay/Bridge: {len(consistent_4)}")

        # ------------------------------------------------------------------
        # Step 5: Compare BB vs GGB
        # ------------------------------------------------------------------
        print(f"\n  Comparing BB vs GGB features...")

        # Features that appear on Bridge in GGB texts
        ggb_bridge_features = set()
        ggb_all_features = set()
        for idx, recs in bridge_features.items():
            ggb_text_set = set(r["text_idx"] for r in recs if not r["is_bb"])
            if ggb_text_set:
                ggb_bridge_features.add(idx)
        for idx, recs in all_features.items():
            ggb_text_set = set(r["text_idx"] for r in recs if not r["is_bb"])
            if ggb_text_set:
                ggb_all_features.add(idx)

        # BB-specific bridge features
        bb_bridge_set = set(bridge_multi_2.keys())
        shared_bridge = bb_bridge_set & ggb_bridge_features
        bb_only_bridge = bb_bridge_set - ggb_bridge_features
        ggb_only_bridge = ggb_bridge_features - bb_bridge_set

        print(f"    Shared Bridge features (BB & GGB): {len(shared_bridge)}")
        print(f"    BB-only Bridge features: {len(bb_only_bridge)}")
        print(f"    GGB-only Bridge features: {len(ggb_only_bridge)}")

        # Bay features in GGB (should be rare - GGB doesn't say "Bay")
        bay_in_ggb = set()
        for idx, recs in bay_features.items():
            ggb_text_set = set(r["text_idx"] for r in recs if not r["is_bb"])
            if ggb_text_set:
                bay_in_ggb.add(idx)
        print(f"    Bay features also in GGB texts: {len(bay_in_ggb)}")

        # ------------------------------------------------------------------
        # Print detailed top features
        # ------------------------------------------------------------------
        print(f"\n  --- Top Bay features (layer {layer}) ---")
        bay_sorted = sorted(
            bay_multi_2.items(),
            key=lambda x: (
                len(set(r["text_idx"] for r in x[1] if r["is_bb"])),
                sum(r["activation"] for r in x[1]),
            ),
            reverse=True,
        )
        for feat_idx, recs in bay_sorted[:10]:
            bb_texts = sorted(set(r["text_idx"] for r in recs if r["is_bb"]))
            avg_act = sum(r["activation"] for r in recs) / len(recs)
            in_ggb = feat_idx in bay_in_ggb
            print(f"    Feature {feat_idx}: {len(bb_texts)} BB texts (avg act={avg_act:.2f})"
                  f" {'[also GGB]' if in_ggb else ''}")
            for r in recs[:5]:
                label = "BB" if r["is_bb"] else "GGB"
                tidx = r["text_idx"] if r["is_bb"] else r["text_idx"] - NUM_BB
                print(f"      {label}[{tidx}] token={r['token']!r} act={r['activation']:.2f}")

        print(f"\n  --- Top Bridge features (layer {layer}) ---")
        bridge_sorted = sorted(
            bridge_multi_2.items(),
            key=lambda x: (
                len(set(r["text_idx"] for r in x[1] if r["is_bb"])),
                sum(r["activation"] for r in x[1]),
            ),
            reverse=True,
        )
        for feat_idx, recs in bridge_sorted[:10]:
            bb_texts = sorted(set(r["text_idx"] for r in recs if r["is_bb"]))
            avg_act = sum(r["activation"] for r in recs) / len(recs)
            shared = feat_idx in shared_bridge
            print(f"    Feature {feat_idx}: {len(bb_texts)} BB texts (avg act={avg_act:.2f})"
                  f" {'[SHARED w/ GGB]' if shared else '[BB-only]'}")
            for r in recs[:5]:
                label = "BB" if r["is_bb"] else "GGB"
                tidx = r["text_idx"] if r["is_bb"] else r["text_idx"] - NUM_BB
                print(f"      {label}[{tidx}] token={r['token']!r} act={r['activation']:.2f}")

        print(f"\n  --- Composite (Bay+Bridge) features (layer {layer}) ---")
        if composite_multi:
            for feat_idx in sorted(composite_multi):
                bay_bb = sorted(set(r["text_idx"] for r in bay_features[feat_idx] if r["is_bb"]))
                bridge_bb = sorted(set(r["text_idx"] for r in bridge_features[feat_idx] if r["is_bb"]))
                bay_act = [r["activation"] for r in bay_features[feat_idx]]
                bridge_act = [r["activation"] for r in bridge_features[feat_idx]]
                print(f"    Feature {feat_idx}:")
                print(f"      Bay: {len(bay_bb)} BB texts, acts={bay_act}")
                print(f"      Bridge: {len(bridge_bb)} BB texts, acts={bridge_act}")
        else:
            print("    (none found)")

        if consistent_4:
            print(f"\n  --- Features in 4+ BB texts on Bay/Bridge (layer {layer}) ---")
            for feat_idx, info in sorted(consistent_4.items(),
                                         key=lambda x: x[1]["bb_text_count"],
                                         reverse=True)[:10]:
                print(f"    Feature {feat_idx}: {info['bb_text_count']} BB texts, "
                      f"on_bay={info['on_bay']}, on_bridge={info['on_bridge']}")

        # ------------------------------------------------------------------
        # Store results for this layer
        # ------------------------------------------------------------------
        def serialize_recs(recs):
            return [
                {
                    "text_idx": r["text_idx"],
                    "token": r["token"],
                    "position": r["position"],
                    "activation": r["activation"],
                    "is_bb": r["is_bb"],
                }
                for r in recs
            ]

        results_by_layer[str(layer)] = {
            "sae_variant": sae_variant_used,
            "d_sae": sae.cfg.d_sae,
            "bay_multi_3plus": {
                str(idx): serialize_recs(recs) for idx, recs in bay_multi_3.items()
            },
            "bay_multi_2plus": {
                str(idx): serialize_recs(recs) for idx, recs in bay_multi_2.items()
            },
            "bridge_multi_3plus": {
                str(idx): serialize_recs(recs) for idx, recs in bridge_multi_3.items()
            },
            "bridge_multi_2plus": {
                str(idx): serialize_recs(recs) for idx, recs in bridge_multi_2.items()
            },
            "composite_features": sorted(composite),
            "composite_multi_text": sorted(composite_multi),
            "consistent_4plus_bb": {
                str(idx): {
                    "bb_text_count": info["bb_text_count"],
                    "on_bay": info["on_bay"],
                    "on_bridge": info["on_bridge"],
                }
                for idx, info in consistent_4.items()
            },
            "ggb_comparison": {
                "shared_bridge_features": sorted(shared_bridge),
                "bb_only_bridge_features": sorted(bb_only_bridge),
                "ggb_only_bridge_features": sorted(ggb_only_bridge),
                "bay_features_in_ggb": sorted(bay_in_ggb),
            },
        }

        # Free SAE memory
        del sae
        if device == "mps":
            torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # Step 6: Summary and comparison with Gemma 2
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SUMMARY: Gemma 3 1B Multi-Text Bay Bridge Scan")
    print("=" * 80)

    for layer_str, layer_data in results_by_layer.items():
        layer = int(layer_str)
        print(f"\n--- Layer {layer} (SAE variant: {layer_data['sae_variant']}) ---")
        print(f"  Bay features in 3+ BB texts: {len(layer_data['bay_multi_3plus'])}")
        print(f"  Bridge features in 3+ BB texts: {len(layer_data['bridge_multi_3plus'])}")
        print(f"  Composite (Bay+Bridge) multi-text: {len(layer_data['composite_multi_text'])}")
        print(f"  Features in 4+ BB texts on Bay/Bridge: {len(layer_data['consistent_4plus_bb'])}")

        comp = layer_data['ggb_comparison']
        print(f"  Shared with GGB: {len(comp['shared_bridge_features'])} bridge features")
        print(f"  BB-only bridge: {len(comp['bb_only_bridge_features'])}")
        print(f"  GGB-only bridge: {len(comp['ggb_only_bridge_features'])}")

    # Composite feature analysis
    print("\n" + "-" * 80)
    print("COMPOSITE 'BAY BRIDGE' FEATURE ANALYSIS")
    print("-" * 80)

    any_composite = False
    for layer_str, layer_data in results_by_layer.items():
        if layer_data["composite_multi_text"]:
            any_composite = True
            print(f"\n  Layer {layer_str}: Found {len(layer_data['composite_multi_text'])} "
                  f"composite features that fire on both 'Bay' and 'Bridge'")
            print(f"    Feature IDs: {layer_data['composite_multi_text']}")

    if not any_composite:
        print("\n  NO composite features found that fire on both 'Bay' and 'Bridge'")
        print("  across multiple texts. This suggests Gemma 3 1B DECOMPOSES 'Bay Bridge'")
        print("  into separate lexical/semantic components, similar to Gemma 2 2B.")

    # Comparison with Gemma 2
    print("\n" + "-" * 80)
    print("GEMMA 3 vs GEMMA 2 COMPARISON")
    print("-" * 80)
    print("  Gemma 2 2B (experiment 07):")
    print("    - Used Neuronpedia API with 16k SAEs on layers 20, 21, 22")
    print("    - Model had 26 layers, d_model=2304")
    print("  Gemma 3 1B (this experiment):")
    print(f"    - Used local SAEs with 16k dictionaries on layers {LAYERS}")
    print(f"    - Model has {model.cfg.n_layers} layers, d_model={model.cfg.d_model}")

    for layer_str, layer_data in results_by_layer.items():
        bay_count = len(layer_data['bay_multi_3plus'])
        bridge_count = len(layer_data['bridge_multi_3plus'])
        comp_count = len(layer_data['composite_multi_text'])
        print(f"\n  Layer {layer_str}:")
        print(f"    Bay features (3+ texts): {bay_count}")
        print(f"    Bridge features (3+ texts): {bridge_count}")
        print(f"    Composite features: {comp_count}")

        if comp_count > 0:
            print("    => Gemma 3 may have UNIFIED Bay Bridge features")
        else:
            print("    => Gemma 3 appears to DECOMPOSE like Gemma 2")

    # ------------------------------------------------------------------
    # Step 7: Save results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "model": "google/gemma-3-1b-pt",
            "device": device,
            "d_model": model.cfg.d_model,
            "n_layers": model.cfg.n_layers,
            "layers_analyzed": LAYERS,
            "sae_variants_tried": SAE_VARIANTS,
            "top_k_per_token": TOP_K,
            "bay_bridge_texts": bay_bridge_texts,
            "ggb_texts": list(ggb_texts),
        },
        "tokenizations": {
            f"{'bb' if i < NUM_BB else 'ggb'}_{i if i < NUM_BB else i - NUM_BB}": all_str_tokens[i]
            for i in range(len(ALL_TEXTS))
        },
        "analysis_by_layer": results_by_layer,
    }

    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
