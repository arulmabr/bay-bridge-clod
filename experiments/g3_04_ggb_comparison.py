"""
Experiment g3_04: Golden Gate Bridge vs Bay Bridge Feature Comparison on Gemma 3 1B
====================================================================================
Gemma 3 equivalent of experiments 03 (GGB top-k scan) and 07 (multi-text BB scan).

For each layer, we:
  1. Load the GemmaScope-2 SAE (16k residual stream, l0_small)
  2. Encode Bay Bridge, Golden Gate Bridge, and control texts
  3. Find top-20 features for each text
  4. Compare feature overlap: shared SF-landmark features, BB-unique, GGB-unique
  5. Log decoder weight norms for the most promising features

Outputs:
    data/gemma3_ggb_comparison.json
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from sae_lens import SAE, HookedSAETransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_PATH = PROJECT_ROOT / "data" / "gemma3_ggb_comparison.json"

BB_TEXT = "The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay."
GGB_TEXT = "The Golden Gate Bridge is an iconic suspension bridge in San Francisco."
CTRL_TEXT = "The weather today is sunny with a high of 72 degrees."

# GemmaScope-2 layers for Gemma 3 1B: curated set + extras
CURATED_LAYERS = [7, 13, 17, 22]
EXTRA_LAYERS = [5, 10, 15, 20, 24]
ALL_LAYERS = sorted(set(CURATED_LAYERS + EXTRA_LAYERS))

TOP_K = 20  # top features per text

# SAE release and ID patterns (try l0_small first, then l0_big)
SAE_RELEASE = "gemma-scope-2-1b-pt-res-all"
SAE_ID_VARIANTS = [
    "layer_{layer}_width_16k_l0_small",
    "layer_{layer}_width_16k_l0_big",
]

# Tokens of interest for Bay Bridge / GGB
BB_KEYWORDS = ["Bay", "bay", " Bay", "Bridge", "bridge", " Bridge"]
GGB_KEYWORDS = ["Golden", "golden", " Golden", "Gate", "gate", " Gate",
                 "Bridge", "bridge", " Bridge"]
BRIDGE_KEYWORDS = ["Bridge", "bridge", " Bridge"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_sae(layer: int, device: str = "cpu") -> SAE | None:
    """Try loading the SAE for a given layer, attempting multiple ID variants."""
    for pattern in SAE_ID_VARIANTS:
        sae_id = pattern.format(layer=layer)
        try:
            sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=sae_id, device=device)
            print(f"  Loaded SAE: {sae_id}")
            return sae
        except Exception as e:
            print(f"  Failed {sae_id}: {str(e)[:80]}")
    return None


def get_top_features(activations: torch.Tensor, k: int = TOP_K) -> list[dict]:
    """
    Given SAE activations of shape (1, seq_len, n_features), return the
    top-k features by max activation across all token positions.

    Returns list of dicts: [{feature_index, max_activation, token_position}, ...]
    """
    # activations: (1, seq_len, n_features)
    acts = activations.squeeze(0)  # (seq_len, n_features)
    # Max activation per feature across all positions
    max_vals, max_positions = acts.max(dim=0)  # (n_features,)
    # Top-k features
    topk_vals, topk_indices = max_vals.topk(k)

    results = []
    for i in range(k):
        feat_idx = topk_indices[i].item()
        results.append({
            "feature_index": feat_idx,
            "max_activation": topk_vals[i].item(),
            "token_position": max_positions[feat_idx].item(),
        })
    return results


def get_token_level_features(activations: torch.Tensor, tokens: list[str],
                             k: int = TOP_K) -> dict:
    """
    For each token, get the top-k features.
    Returns: {token_pos: {token_str, features: [{feature_index, activation}, ...]}}
    """
    acts = activations.squeeze(0)  # (seq_len, n_features)
    result = {}
    for pos in range(acts.shape[0]):
        if pos >= len(tokens):
            break
        token_str = tokens[pos]
        topk_vals, topk_indices = acts[pos].topk(k)
        feats = []
        for j in range(k):
            val = topk_vals[j].item()
            if val > 0:
                feats.append({
                    "feature_index": topk_indices[j].item(),
                    "activation": val,
                })
        result[pos] = {
            "token": token_str,
            "features": feats,
        }
    return result


def features_on_keywords(token_level: dict, keywords: list[str]) -> set[int]:
    """Return set of feature indices that fire on tokens matching keywords."""
    feat_set = set()
    for pos, info in token_level.items():
        token_clean = info["token"].strip()
        if any(kw.strip() in token_clean or token_clean in kw.strip()
               for kw in keywords):
            for f in info["features"]:
                feat_set.add(f["feature_index"])
    return feat_set


def get_features_on_bridge_tokens(token_level: dict) -> list[dict]:
    """
    Return features that fire on both 'Bay'/'Golden'/'Gate' AND 'Bridge' tokens.
    Useful for identifying composite features.
    """
    bridge_feats = set()
    non_bridge_landmark_feats = set()
    bay_gate_golden_keywords = ["Bay", "bay", "Golden", "golden", "Gate", "gate"]

    for pos, info in token_level.items():
        token_clean = info["token"].strip()
        feat_indices = {f["feature_index"] for f in info["features"]}

        if any(kw in token_clean for kw in ["Bridge", "bridge"]):
            bridge_feats.update(feat_indices)
        if any(kw in token_clean for kw in bay_gate_golden_keywords):
            non_bridge_landmark_feats.update(feat_indices)

    return bridge_feats, non_bridge_landmark_feats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 90)
    print("Experiment g3_04: GGB vs Bay Bridge Feature Comparison — Gemma 3 1B")
    print("=" * 90)

    # ------------------------------------------------------------------
    # Step 1: Load model
    # ------------------------------------------------------------------
    from src.experiment_utils import detect_device

    device = detect_device()
    torch.manual_seed(42)
    print(f"\nDevice: {device}")
    print("Loading Gemma 3 1B-PT ...")
    t0 = time.time()
    model = HookedSAETransformer.from_pretrained(
        "google/gemma-3-1b-pt", device=device, dtype=torch.bfloat16
    )
    print(f"Model loaded in {time.time() - t0:.1f}s  (layers={model.cfg.n_layers})")

    # ------------------------------------------------------------------
    # Step 2: Tokenize texts and run forward pass to cache residual stream
    # ------------------------------------------------------------------
    texts = {
        "bay_bridge": BB_TEXT,
        "ggb": GGB_TEXT,
        "control": CTRL_TEXT,
    }

    # Get tokens for display
    token_strs = {}
    for name, text in texts.items():
        toks = model.to_tokens(text)
        str_tokens = model.to_str_tokens(text)
        token_strs[name] = str_tokens
        print(f"\n  {name}: {len(str_tokens)} tokens")
        print(f"    Tokens: {str_tokens}")

    # Cache all residual stream layers in one pass per text
    hook_names = [f"blocks.{layer}.hook_resid_post" for layer in ALL_LAYERS]
    caches = {}
    for name, text in texts.items():
        print(f"\n  Running forward pass for '{name}' ...", end=" ", flush=True)
        _, cache = model.run_with_cache(text, names_filter=hook_names)
        caches[name] = cache
        print("done")

    # Free model memory — we only need the caches now
    del model
    if device == "mps":
        torch.mps.empty_cache()
    print("\nModel freed from memory.")

    # ------------------------------------------------------------------
    # Step 3: Layer-by-layer SAE analysis
    # ------------------------------------------------------------------
    all_layer_results = {}
    all_shared_features = {}
    all_bb_unique = {}
    all_ggb_unique = {}
    promising_features = []  # features that fire on Bay+Bridge in BB text

    for layer in ALL_LAYERS:
        print(f"\n{'='*70}")
        print(f"  Layer {layer}")
        print(f"{'='*70}")

        # Load SAE
        sae = load_sae(layer, device=device)
        if sae is None:
            print(f"  SKIPPING layer {layer} — no SAE available")
            all_layer_results[layer] = {"error": "SAE not available"}
            continue

        sae = sae.to(device)

        hook_name = f"blocks.{layer}.hook_resid_post"
        layer_result = {"layer": layer, "sae_id": str(sae.cfg.sae_id) if hasattr(sae.cfg, 'sae_id') else "unknown"}

        # Encode each text
        text_features = {}  # name -> {top_features, token_level}
        top_feature_sets = {}  # name -> set of feature indices

        for name in texts:
            resid = caches[name][hook_name]  # (1, seq_len, d_model)
            # Encode with SAE
            sae_acts = sae.encode(resid.to(sae.device))  # (1, seq_len, n_features)

            top_feats = get_top_features(sae_acts, k=TOP_K)
            token_level = get_token_level_features(
                sae_acts, token_strs[name], k=TOP_K
            )

            text_features[name] = {
                "top_features": top_feats,
                "token_level": token_level,
            }
            top_feature_sets[name] = {f["feature_index"] for f in top_feats}

            # Print top-5
            print(f"\n  [{name}] Top-5 features:")
            for rank, f in enumerate(top_feats[:5], 1):
                tok_pos = f["token_position"]
                tok_str = token_strs[name][tok_pos] if tok_pos < len(token_strs[name]) else "?"
                print(f"    {rank}. Feature {f['feature_index']:>6d}  "
                      f"act={f['max_activation']:.4f}  "
                      f"token[{tok_pos}]={tok_str!r}")

        # ------------------------------------------------------------------
        # Step 3a: Shared features (BB and GGB, excluding control)
        # ------------------------------------------------------------------
        bb_set = top_feature_sets["bay_bridge"]
        ggb_set = top_feature_sets["ggb"]
        ctrl_set = top_feature_sets["control"]

        shared_bb_ggb = bb_set & ggb_set
        shared_not_ctrl = shared_bb_ggb - ctrl_set  # discriminative shared features
        bb_unique = bb_set - ggb_set - ctrl_set
        ggb_unique = ggb_set - bb_set - ctrl_set
        ctrl_only = ctrl_set - bb_set - ggb_set

        all_shared_features[layer] = sorted(shared_not_ctrl)
        all_bb_unique[layer] = sorted(bb_unique)
        all_ggb_unique[layer] = sorted(ggb_unique)

        print(f"\n  --- Feature Overlap (top-{TOP_K}) ---")
        print(f"    Shared BB & GGB:              {len(shared_bb_ggb)} features")
        print(f"    Shared BB & GGB (not ctrl):   {len(shared_not_ctrl)} features")
        print(f"      -> {sorted(shared_not_ctrl)}")
        print(f"    BB-unique (not GGB, not ctrl): {len(bb_unique)} features")
        print(f"      -> {sorted(bb_unique)}")
        print(f"    GGB-unique (not BB, not ctrl): {len(ggb_unique)} features")
        print(f"      -> {sorted(ggb_unique)}")
        print(f"    Control-only:                  {len(ctrl_only)} features")

        # ------------------------------------------------------------------
        # Step 3b: Features on specific tokens
        # ------------------------------------------------------------------
        bb_token_level = text_features["bay_bridge"]["token_level"]
        ggb_token_level = text_features["ggb"]["token_level"]

        # Features on Bay/Bridge tokens in BB text
        bb_bridge_feats, bb_landmark_feats = get_features_on_bridge_tokens(bb_token_level)
        bb_composite = bb_bridge_feats & bb_landmark_feats  # fire on BOTH Bay and Bridge

        # Features on Golden/Gate/Bridge tokens in GGB text
        ggb_bridge_feats, ggb_landmark_feats = get_features_on_bridge_tokens(ggb_token_level)
        ggb_composite = ggb_bridge_feats & ggb_landmark_feats

        print(f"\n  --- Token-Level Analysis ---")
        print(f"    BB: features on 'Bridge' tokens: {len(bb_bridge_feats)}")
        print(f"    BB: features on 'Bay' tokens:    {len(bb_landmark_feats)}")
        print(f"    BB: composite (Bay+Bridge):      {len(bb_composite)}")
        print(f"    GGB: features on 'Bridge' tokens: {len(ggb_bridge_feats)}")
        print(f"    GGB: features on 'Golden/Gate':   {len(ggb_landmark_feats)}")
        print(f"    GGB: composite (Golden/Gate+Bridge): {len(ggb_composite)}")

        # Cross-text composites: features on bridge tokens in BOTH texts
        cross_bridge = bb_bridge_feats & ggb_bridge_feats
        print(f"    Cross-text 'Bridge' features:    {len(cross_bridge)}")
        if cross_bridge:
            print(f"      -> {sorted(cross_bridge)[:20]}")

        # ------------------------------------------------------------------
        # Step 3c: Identify promising features (fire on Bay AND Bridge in BB)
        # ------------------------------------------------------------------
        for feat_idx in bb_composite:
            # Get activation details
            bay_act = 0.0
            bridge_act = 0.0
            for pos, info in bb_token_level.items():
                token_clean = info["token"].strip()
                for f in info["features"]:
                    if f["feature_index"] == feat_idx:
                        if any(kw in token_clean for kw in ["Bay", "bay"]):
                            bay_act = max(bay_act, f["activation"])
                        if any(kw in token_clean for kw in ["Bridge", "bridge"]):
                            bridge_act = max(bridge_act, f["activation"])

            in_ctrl = feat_idx in ctrl_set
            in_ggb = feat_idx in ggb_set
            promising_features.append({
                "layer": layer,
                "feature_index": feat_idx,
                "bay_activation": bay_act,
                "bridge_activation": bridge_act,
                "in_control": in_ctrl,
                "in_ggb_top20": in_ggb,
            })

        # ------------------------------------------------------------------
        # Step 3d: Decoder weight norms for promising features
        # ------------------------------------------------------------------
        layer_promising = [p for p in promising_features if p["layer"] == layer]
        if layer_promising:
            print(f"\n  --- Promising BB Composite Features (Bay+Bridge) ---")
            for p in layer_promising:
                feat_idx = p["feature_index"]
                # Decoder weight norm
                dec_norm = sae.W_dec[feat_idx].norm().item()
                p["decoder_weight_norm"] = dec_norm
                print(f"    Feature {feat_idx:>6d}: Bay act={p['bay_activation']:.4f}, "
                      f"Bridge act={p['bridge_activation']:.4f}, "
                      f"dec_norm={dec_norm:.4f}, "
                      f"in_ctrl={p['in_control']}, in_ggb={p['in_ggb_top20']}")

        # Save layer result
        layer_result.update({
            "shared_bb_ggb": sorted(shared_bb_ggb),
            "shared_not_ctrl": sorted(shared_not_ctrl),
            "bb_unique": sorted(bb_unique),
            "ggb_unique": sorted(ggb_unique),
            "bb_top_features": text_features["bay_bridge"]["top_features"],
            "ggb_top_features": text_features["ggb"]["top_features"],
            "ctrl_top_features": text_features["control"]["top_features"],
            "bb_composite_features": sorted(bb_composite),
            "ggb_composite_features": sorted(ggb_composite),
            "cross_bridge_features": sorted(cross_bridge),
            "n_shared": len(shared_bb_ggb),
            "n_shared_not_ctrl": len(shared_not_ctrl),
            "n_bb_unique": len(bb_unique),
            "n_ggb_unique": len(ggb_unique),
            "n_bb_composite": len(bb_composite),
            "n_ggb_composite": len(ggb_composite),
            "n_cross_bridge": len(cross_bridge),
        })

        # Save token-level data (convert int keys to str for JSON)
        for name in texts:
            tl = text_features[name]["token_level"]
            layer_result[f"{name}_token_level"] = {
                str(k): v for k, v in tl.items()
            }

        all_layer_results[layer] = layer_result

        # Free SAE memory
        del sae
        if device == "mps":
            torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # Step 4: Cross-layer summary and analysis
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("CROSS-LAYER SUMMARY")
    print("=" * 90)

    print("\n  Layer | Shared(BB&GGB) | Shared(no ctrl) | BB-unique | GGB-unique | BB-composite | Cross-Bridge")
    print("  " + "-" * 95)
    for layer in ALL_LAYERS:
        lr = all_layer_results.get(layer, {})
        if "error" in lr:
            print(f"  {layer:5d} | {'ERROR':^14s} |")
            continue
        print(f"  {layer:5d} | {lr.get('n_shared', 0):>14d} | "
              f"{lr.get('n_shared_not_ctrl', 0):>15d} | "
              f"{lr.get('n_bb_unique', 0):>9d} | "
              f"{lr.get('n_ggb_unique', 0):>10d} | "
              f"{lr.get('n_bb_composite', 0):>12d} | "
              f"{lr.get('n_cross_bridge', 0):>12d}")

    # ------------------------------------------------------------------
    # Analysis questions
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("KEY ANALYSIS QUESTIONS")
    print("=" * 90)

    # Q1: Does Gemma 3 1B have an SF landmarks feature analogous to Gemma 2's 4183?
    print("\n  Q1: SF Landmarks Feature (analogous to Gemma 2's 21:4183)?")
    print("  " + "-" * 70)

    # Look for features shared between BB and GGB across multiple layers
    feature_frequency = defaultdict(list)  # feat_idx -> list of layers it appears in shared set
    for layer in ALL_LAYERS:
        lr = all_layer_results.get(layer, {})
        for feat_idx in lr.get("shared_not_ctrl", []):
            feature_frequency[feat_idx].append(layer)

    # Also check cross-bridge features
    cross_bridge_frequency = defaultdict(list)
    for layer in ALL_LAYERS:
        lr = all_layer_results.get(layer, {})
        for feat_idx in lr.get("cross_bridge_features", []):
            cross_bridge_frequency[feat_idx].append(layer)

    # Features shared across multiple layers suggest a robust SF landmark concept
    multi_layer_shared = {idx: layers for idx, layers in feature_frequency.items()
                          if len(layers) >= 2}
    if multi_layer_shared:
        print(f"    Found {len(multi_layer_shared)} features shared (BB & GGB, not ctrl) across 2+ layers:")
        for idx, layers in sorted(multi_layer_shared.items(), key=lambda x: -len(x[1])):
            print(f"      Feature {idx}: layers {layers}")
    else:
        print("    No features shared across multiple layers.")
        # Look at best single-layer shared features
        best_shared_layers = sorted(
            [(layer, lr.get("n_shared_not_ctrl", 0))
             for layer, lr in all_layer_results.items() if isinstance(lr, dict) and "error" not in lr],
            key=lambda x: -x[1]
        )
        if best_shared_layers and best_shared_layers[0][1] > 0:
            best_layer = best_shared_layers[0][0]
            print(f"    Best layer for shared features: layer {best_layer} "
                  f"({best_shared_layers[0][1]} shared features)")
            print(f"    Shared features: {all_layer_results[best_layer].get('shared_not_ctrl', [])}")

    # Q2: Does Bay Bridge decompose into components in Gemma 3?
    print(f"\n  Q2: Bay Bridge Decomposition?")
    print("  " + "-" * 70)

    total_composite = sum(all_layer_results.get(layer, {}).get("n_bb_composite", 0)
                          for layer in ALL_LAYERS)
    total_bb_unique = sum(all_layer_results.get(layer, {}).get("n_bb_unique", 0)
                          for layer in ALL_LAYERS)

    if total_composite > 0:
        print(f"    Found {total_composite} composite features (Bay+Bridge) across all layers")
        print(f"    Found {total_bb_unique} BB-unique features across all layers")
        if total_bb_unique > total_composite:
            print("    -> Bay Bridge shows DECOMPOSITION: more unique features than composites")
            print("       The model represents Bay Bridge via separate Bay + Bridge components")
        else:
            print("    -> Bay Bridge may have UNIFIED features (composites >= unique)")
    else:
        print("    No composite features found — Bay Bridge fully decomposes into")
        print("    separate Bay and Bridge components in Gemma 3 1B.")

    # Promising features ranked
    print(f"\n  --- Promising Features Ranked ---")
    # Sort by: not in control first, then by min(bay_act, bridge_act)
    promising_sorted = sorted(
        promising_features,
        key=lambda p: (not p["in_control"],
                       min(p["bay_activation"], p["bridge_activation"])),
        reverse=True,
    )
    if promising_sorted:
        print(f"  Top-10 composite features (fire on both Bay and Bridge in BB text):")
        for i, p in enumerate(promising_sorted[:10], 1):
            dec_str = f", dec_norm={p['decoder_weight_norm']:.4f}" if 'decoder_weight_norm' in p else ""
            print(f"    {i:2d}. Layer {p['layer']:2d}, Feature {p['feature_index']:>6d}: "
                  f"Bay={p['bay_activation']:.4f}, Bridge={p['bridge_activation']:.4f}"
                  f"{dec_str}"
                  f" {'[CTRL]' if p['in_control'] else ''}"
                  f" {'[GGB]' if p['in_ggb_top20'] else ''}")
    else:
        print("    No composite features found across any layer.")

    # Q3: Feature overlap at each layer
    print(f"\n  Q3: Feature Overlap Between BB and GGB at Each Layer")
    print("  " + "-" * 70)
    for layer in ALL_LAYERS:
        lr = all_layer_results.get(layer, {})
        if "error" in lr:
            continue
        n_shared = lr.get("n_shared", 0)
        n_total = TOP_K * 2  # total possible if no overlap
        overlap_pct = n_shared / TOP_K * 100 if TOP_K > 0 else 0
        print(f"    Layer {layer:2d}: {n_shared:2d}/{TOP_K} shared "
              f"({overlap_pct:.0f}% overlap), "
              f"{lr.get('n_shared_not_ctrl', 0)} discriminative")

    # ------------------------------------------------------------------
    # Step 5: Save results
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "model": "google/gemma-3-1b-pt",
            "sae_release": SAE_RELEASE,
            "layers": ALL_LAYERS,
            "curated_layers": CURATED_LAYERS,
            "top_k": TOP_K,
            "texts": texts,
        },
        "layer_results": {str(k): v for k, v in all_layer_results.items()},
        "promising_features": promising_sorted,
        "cross_layer_analysis": {
            "shared_features_by_layer": {
                str(k): v for k, v in all_shared_features.items()
            },
            "bb_unique_by_layer": {
                str(k): v for k, v in all_bb_unique.items()
            },
            "ggb_unique_by_layer": {
                str(k): v for k, v in all_ggb_unique.items()
            },
            "multi_layer_shared_features": {
                str(k): v for k, v in multi_layer_shared.items()
            },
        },
    }

    with open(OUTPUT_PATH, "w") as fp:
        json.dump(output, fp, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_PATH}")

    print("\n" + "=" * 90)
    print("DONE")
    print("=" * 90)


if __name__ == "__main__":
    main()
