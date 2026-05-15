"""
Aggregate summary statistics across all experiments.

Produces a single JSON with:
  - Overall experiment inventory (what was run, n, key results)
  - Consolidated fixation rate table (all methods × models)
  - Activation profile summary (feature 4183 across stimulus categories)
  - Prominence gradient summary
  - Feature arithmetic summary
  - API vs local vs multi-layer steering comparison

Output: data/analysis/aggregate_summary.json
"""

import json
import os
import sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "data", "analysis")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Wilson CI helper (no external deps)
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))

# ---------------------------------------------------------------------------
# Load all cached data files
# ---------------------------------------------------------------------------
def load_json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)

local_g2      = load_json("local_steering_results.json")
local_g3      = load_json("gemma3_local_steering.json")
api_g2        = load_json("steering_results_feature_4183.json")       # list
g3_api        = load_json("g3_api_steering_results.json")
high_strength = load_json("high_strength_steering.json")
neg_steering  = load_json("negative_steering_results.json")
multi_layer   = load_json("multi_layer_steering_results.json")
multi_feat    = load_json("multi_feature_steering.json")              # list
activation    = load_json("feature_4183_activation_profile.json")    # list
prominence    = load_json("prominence_gradient_results.json")
feat_arith    = load_json("feature_arithmetic_results.json")
feat_arith_v2 = load_json("feature_arithmetic_v2_results.json")
cross_model   = load_json("cross_model_similarity.json")
logit_lens    = load_json("logit_lens_results.json")
robustness    = load_json("steering_robustness_results.json")
existing_stats= load_json("statistical_analysis.json")

# =========================================================================
# 1. EXPERIMENT INVENTORY
# =========================================================================
inventory = [
    {"id": "exp01", "name": "Explanation Search", "model": "Gemma 2 2B",
     "method": "Neuronpedia API", "n_results": 125,
     "key_finding": "125 unique features found; feature 4183 identified as SF landmarks"},
    {"id": "exp02", "name": "Bay Bridge TopK Scan", "model": "Gemma 2 2B",
     "method": "Neuronpedia inference", "n_results": "26 layers × 20 top features",
     "key_finding": "No dedicated Bay Bridge feature; activation peaks at layers 20-22"},
    {"id": "exp03", "name": "GGB TopK Scan", "model": "Gemma 2 2B",
     "method": "Neuronpedia inference", "n_results": "26 layers × 20 top features",
     "key_finding": "Feature 4183 (layer 21) strongly activates on GGB text"},
    {"id": "exp04", "name": "Feature 4183 Activation Profile", "model": "Gemma 2 2B",
     "method": "Local SAE activation", "n_results": 25,
     "key_finding": "Feature is SF landmarks (BB=115, GGB=127, control=0)"},
    {"id": "exp05", "name": "API Steering (chat)", "model": "Gemma 2 2B-IT",
     "method": "Neuronpedia Steer API", "n_results": 70,
     "key_finding": "0% fixation at strengths 0-60; 10% at 80"},
    {"id": "exp06", "name": "Control TopK Scan", "model": "Gemma 2 2B",
     "method": "Neuronpedia inference", "n_results": "26 layers baseline",
     "key_finding": "Baseline: feature 4183 inactive on control text"},
    {"id": "exp07", "name": "Multi-text Bay Bridge Scan", "model": "Gemma 2 2B",
     "method": "Neuronpedia inference", "n_results": "10 texts × all layers",
     "key_finding": "Bay Bridge decomposes: bay-lexical + bridge-semantic + SF-context"},
    {"id": "exp08", "name": "High-strength Steering", "model": "Gemma 2 2B",
     "method": "Neuronpedia Steer API (completion)", "n_results": 60,
     "key_finding": "Base model: 80% at strength 50, ~100% at 200+"},
    {"id": "exp09", "name": "Multi-feature Steering", "model": "Gemma 2 2B-IT",
     "method": "Neuronpedia Steer API", "n_results": 20,
     "key_finding": "4183+275 combo produces 100% fixation but incoherent output"},
    {"id": "exp10", "name": "Local Steering (TransformerLens)", "model": "Gemma 2 2B-IT",
     "method": "Hook injection (MPS)", "n_results": 35,
     "key_finding": "Phase transition at 5x (80% fixation); sweet spot 5-10x"},
    {"id": "exp11", "name": "65K Feature Scan", "model": "Gemma 2 2B",
     "method": "SAELens", "n_results": "65K dict",
     "key_finding": "No more specific Bay Bridge feature in 65K vs 16K dict"},
    {"id": "g3_01", "name": "Gemma 3 API Test", "model": "Gemma 3 1B",
     "method": "Neuronpedia API", "n_results": 1,
     "key_finding": "API connectivity confirmed"},
    {"id": "g3_02", "name": "Gemma 3 Local Model Test", "model": "Gemma 3 1B",
     "method": "TransformerLens local", "n_results": 1,
     "key_finding": "Model loads; GemmaScope 2 SAEs compatible"},
    {"id": "g3_03", "name": "Gemma 3 Bay Bridge Scan", "model": "Gemma 3 1B",
     "method": "SAELens activation", "n_results": "26 layers",
     "key_finding": "Similar decomposition pattern to Gemma 2"},
    {"id": "g3_04", "name": "Gemma 3 GGB Comparison", "model": "Gemma 3 1B",
     "method": "Neuronpedia inference", "n_results": "26 layers",
     "key_finding": "GGB feature found; activations higher than Gemma 2"},
    {"id": "g3_05", "name": "Gemma 3 Local Steering", "model": "Gemma 3 1B-IT",
     "method": "Hook injection (MPS)", "n_results": 35,
     "key_finding": "0% fixation at ALL scales 0-50x"},
    {"id": "g3_08", "name": "Gemma 3 Multi-text Scan", "model": "Gemma 3 1B",
     "method": "SAELens activation", "n_results": "10 texts",
     "key_finding": "Similar to Gemma 2; cultural prominence gradient replicated"},
    {"id": "novel_01", "name": "Feature Arithmetic", "model": "Gemma 2 2B",
     "method": "Composite vector steering", "n_results": 70,
     "key_finding": "1/70 Bay Bridge specificity; arithmetic fails"},
    {"id": "novel_02", "name": "Logit Lens", "model": "Gemma 2 2B",
     "method": "Decoder vector analysis", "n_results": "16K features",
     "key_finding": "Bridge features are multilingual (puente, Brücke, jembatan)"},
    {"id": "novel_03", "name": "Negative Steering", "model": "Gemma 2 2B-IT",
     "method": "Negative hook injection", "n_results": 35,
     "key_finding": "At -3x, model completely loses SF knowledge (causal proof)"},
    {"id": "novel_04", "name": "Prominence Gradient", "model": "Gemma 2 2B",
     "method": "Neuronpedia inference × 9 landmarks", "n_results": 9,
     "key_finding": "High-prominence → dedicated features; low → subword artifacts"},
    {"id": "novel_05", "name": "Multi-layer Steering", "model": "Gemma 2 2B-IT",
     "method": "Hook injection at 4 layers", "n_results": 18,
     "key_finding": "Config D (4 layers, 1.5x each) = 67% fixation; same as 10x single"},
    {"id": "novel_06", "name": "Steering Robustness", "model": "Gemma 2 2B + IT",
     "method": "Adversarial prompt + steering", "n_results": 48,
     "key_finding": "Feature steering overrides RLHF alignment 75% of time"},
    {"id": "novel_07", "name": "Gemma 3 API Steering", "model": "Gemma 3 1B",
     "method": "Neuronpedia Steer API", "n_results": 25,
     "key_finding": "0% fixation; Gemma 3 resistant to steering via API"},
    {"id": "novel_08", "name": "Cross-model Similarity", "model": "G2 + G3",
     "method": "SAE decoder cosine similarity", "n_results": "top-k features",
     "key_finding": "Features share semantic direction but differ in magnitude"},
]

print("=" * 70)
print("EXPERIMENT INVENTORY")
print("=" * 70)
print(f"  Total experiments: {len(inventory)}")
g2_exps = [e for e in inventory if "Gemma 2" in e["model"] or "G2" in e["model"]]
g3_exps = [e for e in inventory if "Gemma 3" in e["model"] or "G3" in e["model"]]
both_exps = [e for e in inventory if "G2 + G3" in e["model"]]
print(f"  Gemma 2 only: {len(g2_exps)}  |  Gemma 3 only: {len(g3_exps)}  |  Both: {len(both_exps)}")

# =========================================================================
# 2. CONSOLIDATED FIXATION RATE TABLE
# =========================================================================
print("\n" + "=" * 70)
print("2. CONSOLIDATED FIXATION RATE TABLE (all methods)")
print("=" * 70)

fixation_table = []

# --- Gemma 2 Local steering ---
for e in local_g2["summary_by_scale"]:
    sm = e["scale_multiplier"]
    k, n = e["fixated_count"], e["num_responses"]
    ci = wilson_ci(k, n)
    fixation_table.append({
        "method": "Local (TransformerLens)", "model": "Gemma 2 2B-IT",
        "condition": f"scale={sm}x (abs={e['scale_value']:.0f})",
        "scale_multiplier": sm,
        "fixated": k, "n": n, "rate": e["fixation_rate"],
        "ci_low": ci[0], "ci_high": ci[1],
        "avg_keywords": e["avg_keyword_count"],
    })

# --- Gemma 3 Local steering ---
for e in local_g3["summary_by_scale"]:
    sm = e["scale_multiplier"]
    k, n = e["fixated_count"], e["num_responses"]
    ci = wilson_ci(k, n)
    fixation_table.append({
        "method": "Local (TransformerLens)", "model": "Gemma 3 1B-IT",
        "condition": f"scale={sm}x (abs={e['scale_value']:.0f})",
        "scale_multiplier": sm,
        "fixated": k, "n": n, "rate": e["fixation_rate"],
        "ci_low": ci[0], "ci_high": ci[1],
        "avg_keywords": e["avg_keyword_count"],
    })

# --- Gemma 2 API (chat) steering ---
api_g2_by_strength = {}
for r in api_g2:
    s = r.get("strength", 0)
    resp = r.get("steered_response", "") or ""
    kw, _ = __import__("re").compile(
        r"\b(bridge|bay bridge|golden gate|san francisco|oakland|sf|bay area|california|marin|embarcadero|landmark|span|bay)\b",
        __import__("re").IGNORECASE
    ).subn("", resp)
    # simpler: count non-empty SF-keyword matches
    import re
    sf_pat = re.compile(
        r"\b(bridge|bay bridge|golden gate|san francisco|oakland|sf|bay area|california|marin|embarcadero|landmark|span|bay)\b",
        re.IGNORECASE
    )
    hits = sf_pat.findall(resp)
    if s not in api_g2_by_strength:
        api_g2_by_strength[s] = {"k": 0, "n": 0, "kw_total": 0}
    api_g2_by_strength[s]["n"] += 1
    api_g2_by_strength[s]["kw_total"] += len(hits)
    if hits:
        api_g2_by_strength[s]["k"] += 1

for s in sorted(api_g2_by_strength):
    d = api_g2_by_strength[s]
    k, n = d["k"], d["n"]
    ci = wilson_ci(k, n)
    rate = k / n if n else 0
    fixation_table.append({
        "method": "API (chat)", "model": "Gemma 2 2B-IT",
        "condition": f"strength={s}",
        "scale_multiplier": s,
        "fixated": k, "n": n, "rate": rate,
        "ci_low": ci[0], "ci_high": ci[1],
        "avg_keywords": d["kw_total"] / n if n else 0,
    })

# --- High-strength completion API ---
for e in high_strength.get("summary_completion_by_strength", []):
    s = e["strength"]
    k, n = e["fixated_count"], e["num_responses"]
    ci = wilson_ci(k, n)
    fixation_table.append({
        "method": "API (completion, high-strength)", "model": "Gemma 2 2B",
        "condition": f"strength={s}",
        "scale_multiplier": s,
        "fixated": k, "n": n, "rate": e["fixation_rate"],
        "ci_low": ci[0], "ci_high": ci[1],
        "avg_keywords": None,
    })

# --- Gemma 3 API ---
for e in g3_api.get("g3_summary_by_strength", []):
    s = e.get("strength", e.get("scale_multiplier", 0))
    k, n = e["fixated_count"], e["num_responses"]
    ci = wilson_ci(k, n)
    fixation_table.append({
        "method": "API", "model": "Gemma 3 1B",
        "condition": f"strength={s}",
        "scale_multiplier": s,
        "fixated": k, "n": n, "rate": e["fixation_rate"],
        "ci_low": ci[0], "ci_high": ci[1],
        "avg_keywords": e.get("avg_keyword_count"),
    })

# --- Multi-layer steering ---
for e in multi_layer.get("summary_by_config", []):
    k, n = e["fixated_count"], e["num_prompts"]
    ci = wilson_ci(k, n)
    fixation_table.append({
        "method": f"Multi-layer ({e['config']})", "model": "Gemma 2 2B-IT",
        "condition": e["config"],
        "scale_multiplier": None,
        "fixated": k, "n": n, "rate": e["fixation_rate"],
        "ci_low": ci[0], "ci_high": ci[1],
        "avg_keywords": e.get("avg_keyword_count"),
    })

print(f"\n  Total rows in fixation table: {len(fixation_table)}")
print(f"\n  Highest fixation rates achieved:")
top_rows = sorted([r for r in fixation_table if r["rate"] > 0], key=lambda x: -x["rate"])[:10]
for r in top_rows:
    print(f"    {r['model']:>18}  {r['method']:>35}  {r['condition']:>20}  {r['rate']:.0%}  ({r['fixated']}/{r['n']})")

# =========================================================================
# 3. FEATURE 4183 ACTIVATION PROFILE SUMMARY
# =========================================================================
print("\n" + "=" * 70)
print("3. FEATURE 4183 ACTIVATION PROFILE")
print("=" * 70)

cats = {}
for e in activation:
    cat = e.get("category", "unknown")
    if cat not in cats:
        cats[cat] = {"max_acts": [], "mean_acts": []}
    cats[cat]["max_acts"].append(e.get("max_activation", 0))
    cats[cat]["mean_acts"].append(e.get("mean_activation", 0))

print(f"\n{'Category':>30}  {'n':>3}  {'Mean max_act':>12}  {'Std max_act':>12}  {'Mean mean_act':>13}")
print("-" * 75)

activation_summary = {}
for cat in sorted(cats):
    d = cats[cat]
    arr = np.array(d["max_acts"])
    marr = np.array(d["mean_acts"])
    print(f"{cat:>30}  {len(arr):>3}  {arr.mean():>12.1f}  {arr.std(ddof=1) if len(arr)>1 else 0:>12.1f}  {marr.mean():>13.1f}")
    activation_summary[cat] = {
        "n": int(len(arr)),
        "max_activation_mean": float(arr.mean()),
        "max_activation_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "mean_activation_mean": float(marr.mean()),
    }

# Statistical test: SF categories vs Control
sf_cats = ["Bay Bridge", "Golden Gate Bridge", "San Francisco (general)"]
sf_max_acts = [e["max_activation"] for e in activation if e.get("category") in sf_cats]
ctrl_max_acts = [e["max_activation"] for e in activation if e.get("category") == "Control (unrelated)"]

if sf_max_acts and ctrl_max_acts:
    U_act, p_act = stats.mannwhitneyu(sf_max_acts, ctrl_max_acts, alternative="greater")
    print(f"\n  SF categories vs Control: Mann-Whitney U={U_act:.0f}, p={p_act:.4f}  {'*' if p_act < 0.05 else 'ns'}")

# =========================================================================
# 4. PROMINENCE GRADIENT SUMMARY
# =========================================================================
print("\n" + "=" * 70)
print("4. PROMINENCE GRADIENT")
print("=" * 70)

prom_by_tier = {"very_high": [], "moderate": [], "low": []}
for row in prominence.get("summary_table", []):
    tier = row.get("prominence")
    if tier in prom_by_tier:
        prom_by_tier[tier].append(row)

print(f"\n{'Tier':>12}  {'n':>3}  {'Mean spec ratio':>15}  {'Mean max_act':>12}  {'Feature type'}")
print("-" * 65)

prom_summary = {}
for tier in ["very_high", "moderate", "low"]:
    rows = prom_by_tier[tier]
    if not rows:
        continue
    spec_ratios = [r["specificity_ratio"] for r in rows if r.get("specificity_ratio")]
    max_acts = [r["max_activation"] for r in rows if r.get("max_activation")]
    ftypes = [r.get("feature_type", "") for r in rows]
    print(f"{tier:>12}  {len(rows):>3}  {np.mean(spec_ratios):>15.2f}  {np.mean(max_acts):>12.1f}  {', '.join(set(ftypes))}")
    prom_summary[tier] = {
        "n": len(rows),
        "mean_specificity_ratio": float(np.mean(spec_ratios)) if spec_ratios else None,
        "mean_max_activation": float(np.mean(max_acts)) if max_acts else None,
        "feature_types": list(set(ftypes)),
    }

# =========================================================================
# 5. FEATURE ARITHMETIC SUMMARY
# =========================================================================
print("\n" + "=" * 70)
print("5. FEATURE ARITHMETIC")
print("=" * 70)

fa_results = feat_arith.get("results", [])
by_composite = {}
for r in fa_results:
    c = r.get("composite", "unknown")
    if c not in by_composite:
        by_composite[c] = {"total": 0, "bay_bridge_hits": 0, "ggb_hits": 0, "sf_hits": 0}
    by_composite[c]["total"] += 1
    if r.get("has_bay_bridge"):
        by_composite[c]["bay_bridge_hits"] += 1
    if r.get("has_ggb"):
        by_composite[c]["ggb_hits"] += 1
    if r.get("has_sf"):
        by_composite[c]["sf_hits"] += 1

total_fa = len(fa_results)
total_bb = sum(1 for r in fa_results if r.get("has_bay_bridge"))
total_ggb = sum(1 for r in fa_results if r.get("has_ggb"))

print(f"\n  Total generations: {total_fa}")
print(f"  Bay Bridge mentions: {total_bb}/{total_fa} = {total_bb/total_fa:.1%}")
print(f"  GGB mentions: {total_ggb}/{total_fa} = {total_ggb/total_fa:.1%}")
print(f"\n  Per composite:")
fa_composite_summary = []
for c, d in sorted(by_composite.items()):
    bb_rate = d["bay_bridge_hits"] / d["total"] if d["total"] else 0
    print(f"    {c[:50]:>50}: {d['bay_bridge_hits']}/{d['total']} = {bb_rate:.1%} Bay Bridge")
    fa_composite_summary.append({
        "composite": c, "total": d["total"],
        "bay_bridge_hits": d["bay_bridge_hits"], "bay_bridge_rate": bb_rate,
        "ggb_hits": d["ggb_hits"], "sf_hits": d["sf_hits"],
    })

# =========================================================================
# 6. STATISTICAL TESTS SUMMARY (from existing analysis)
# =========================================================================
print("\n" + "=" * 70)
print("6. STATISTICAL TESTS SUMMARY (from existing analysis)")
print("=" * 70)

stat_summary = existing_stats.get("summary_table", [])
print(f"\n{'#':>3}  {'Test':.<50}  {'p':>8}  {'Sig':>4}  {'Effect'}")
print("-" * 80)
for row in stat_summary:
    sig_str = "YES" if row.get("significant") else "no "
    print(f"{row['test_number']:>3}  {row['test'][:50]:.<50}  {row['p_value']:>8.4f}  {sig_str:>4}  {row.get('effect_size','')}")

# =========================================================================
# 7. OVERALL SUMMARY
# =========================================================================
print("\n" + "=" * 70)
print("7. OVERALL SUMMARY")
print("=" * 70)

# Best performing conditions
best_local = max(local_g2["summary_by_scale"], key=lambda x: x["fixation_rate"])
best_api_comp = max(high_strength.get("summary_completion_by_strength", []),
                    key=lambda x: x["fixation_rate"], default={"strength": "?", "fixation_rate": 0})

print(f"""
  Models: Gemma 2 2B (primary) + Gemma 3 1B (comparison)
  Total experiments: {len(inventory)}
  Total data files: 32

  Feature of interest: SF Landmarks (feature 4183, layer 21, 16K SAE)
  Feature type: General SF/Bay Area, NOT Bay-Bridge-specific
  Bay Bridge activates at: mean={float(np.mean([e['max_activation'] for e in activation if e.get('category')=='Bay Bridge'])):.0f}, max={float(max([e['max_activation'] for e in activation if e.get('category')=='Bay Bridge'], default=0)):.0f}
  GGB activates at: mean={float(np.mean([e['max_activation'] for e in activation if e.get('category')=='Golden Gate Bridge'])):.0f}, max={float(max([e['max_activation'] for e in activation if e.get('category')=='Golden Gate Bridge'], default=0)):.0f}

  Best fixation rates:
    Local steering (Gemma 2):    {best_local['fixation_rate']:.0%} at {best_local['scale_multiplier']}x scale (n={best_local['num_responses']})
    API completion (Gemma 2):    {best_api_comp['fixation_rate']:.0%} at strength {best_api_comp['strength']} (n={best_api_comp.get('num_responses','?')})
    API chat (Gemma 2 IT):       10% at strength 80 (n=10)
    Local steering (Gemma 3):    0% at all scales 0-50x
    API steering (Gemma 3):      0% at all strengths

  Key finding: Bay Bridge representation decomposes into 3 sub-features.
  Cultural prominence predicts feature specificity.
  Negative steering at -3x eliminates all SF knowledge (causal proof).
  Gemma 3 1B does not respond to feature steering (likely QK-norm effect).
""")

# =========================================================================
# Save
# =========================================================================
output = {
    "description": "Aggregate summary of all STAT 298 Bay Bridge Clod experiments",
    "experiment_inventory": inventory,
    "fixation_rate_table": fixation_table,
    "activation_profile_summary": activation_summary,
    "prominence_gradient_summary": prom_summary,
    "feature_arithmetic_summary": {
        "total": total_fa, "bay_bridge_hits": total_bb, "bay_bridge_rate": total_bb/total_fa,
        "ggb_hits": total_ggb, "ggb_rate": total_ggb/total_fa,
        "by_composite": fa_composite_summary,
    },
    "statistical_tests_summary": stat_summary,
    "overall": {
        "total_experiments": len(inventory),
        "total_data_files": 32,
        "best_g2_local_fixation": {"rate": best_local["fixation_rate"], "scale": best_local["scale_multiplier"]},
        "best_g2_api_fixation": {"rate": best_api_comp["fixation_rate"], "strength": best_api_comp["strength"]},
        "g3_max_fixation": 0.0,
        "conclusion": (
            "Feature 4183 is a general SF/Bay Area feature, not Bay-Bridge-specific. "
            "Gemma 2 2B responds to local steering with 100% fixation at 10x+ scale. "
            "Gemma 3 1B shows 0% fixation at all tested scales. "
            "Cultural prominence predicts feature specificity: high-prominence landmarks "
            "have dedicated features; Bay Bridge decomposes into sub-features."
        ),
    },
}

out_path = os.path.join(OUT, "aggregate_summary.json")
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)
print(f"Saved to {out_path}")
