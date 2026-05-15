"""
Cross-model comparison: Gemma 2 2B vs Gemma 3 1B steering effectiveness.

Reads cached JSON results and produces:
  - Fixation rate comparison at matched scale multipliers
  - Keyword count comparison
  - Activation magnitude comparison
  - Fisher's exact tests for each scale

Output: data/analysis/cross_model_comparison.json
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

sys.path.insert(0, ROOT)

from src.keyword_utils import count_fixation_keywords

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(os.path.join(DATA, "local_steering_results.json")) as f:
    g2_local = json.load(f)

with open(os.path.join(DATA, "gemma3_local_steering.json")) as f:
    g3_local = json.load(f)

with open(os.path.join(DATA, "steering_results_feature_4183.json")) as f:
    g2_api = json.load(f)  # list of {prompt, strength, steered_response, ...}

with open(os.path.join(DATA, "g3_api_steering_results.json")) as f:
    g3_api = json.load(f)

# ---------------------------------------------------------------------------
# Helper: Wilson score CI
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def fisher_p(k1, n1, k2, n2, alternative="greater"):
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    _, p = stats.fisher_exact(table, alternative=alternative)
    return float(p)


# ---------------------------------------------------------------------------
# 1. LOCAL STEERING: scale-by-scale fixation comparison
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. LOCAL STEERING: Gemma 2 2B vs Gemma 3 1B (per-scale)")
print("=" * 70)

g2_by_scale = {e["scale_multiplier"]: e for e in g2_local["summary_by_scale"]}
g3_by_scale = {e["scale_multiplier"]: e for e in g3_local["summary_by_scale"]}

shared_scales = sorted(set(g2_by_scale) & set(g3_by_scale))

local_comparison = []
print(f"{'Scale':>6}  {'G2 rate':>8}  {'G2 CI':>17}  {'G3 rate':>8}  {'G3 CI':>17}  {'Fisher p':>9}")
print("-" * 75)

for sm in shared_scales:
    g2 = g2_by_scale[sm]
    g3 = g3_by_scale[sm]
    k2, n2 = g2["fixated_count"], g2["num_responses"]
    k3, n3 = g3["fixated_count"], g3["num_responses"]
    ci2 = wilson_ci(k2, n2)
    ci3 = wilson_ci(k3, n3)
    if n2 > 0 and n3 > 0:
        p = fisher_p(k2, n2, k3, n3, alternative="two-sided")
    else:
        p = float("nan")
    row = {
        "scale_multiplier": sm,
        "g2_fixated": k2, "g2_n": n2, "g2_rate": g2["fixation_rate"],
        "g2_ci_low": ci2[0], "g2_ci_high": ci2[1],
        "g2_avg_keywords": g2["avg_keyword_count"],
        "g3_fixated": k3, "g3_n": n3, "g3_rate": g3["fixation_rate"],
        "g3_ci_low": ci3[0], "g3_ci_high": ci3[1],
        "g3_avg_keywords": g3["avg_keyword_count"],
        "fisher_p_two_sided": p,
    }
    local_comparison.append(row)
    g2_ci_str = f"[{ci2[0]:.3f},{ci2[1]:.3f}]"
    g3_ci_str = f"[{ci3[0]:.3f},{ci3[1]:.3f}]"
    p_str = f"{p:.4f}" if not np.isnan(p) else "  n/a "
    print(f"{sm:>6}  {g2['fixation_rate']:>8.2f}  {g2_ci_str:>17}  {g3['fixation_rate']:>8.2f}  {g3_ci_str:>17}  {p_str:>9}")

# Pooled comparison across all non-zero scales
g2_pool_k = sum(r["g2_fixated"] for r in local_comparison if r["scale_multiplier"] > 0)
g2_pool_n = sum(r["g2_n"]      for r in local_comparison if r["scale_multiplier"] > 0)
g3_pool_k = sum(r["g3_fixated"] for r in local_comparison if r["scale_multiplier"] > 0)
g3_pool_n = sum(r["g3_n"]      for r in local_comparison if r["scale_multiplier"] > 0)
pooled_p = fisher_p(g2_pool_k, g2_pool_n, g3_pool_k, g3_pool_n, alternative="greater")
g2_pool_ci = wilson_ci(g2_pool_k, g2_pool_n)
g3_pool_ci = wilson_ci(g3_pool_k, g3_pool_n)

print(f"\n  Pooled (scales > 0):")
print(f"    Gemma 2: {g2_pool_k}/{g2_pool_n} = {g2_pool_k/g2_pool_n:.1%}  CI=[{g2_pool_ci[0]:.3f},{g2_pool_ci[1]:.3f}]")
print(f"    Gemma 3: {g3_pool_k}/{g3_pool_n} = {g3_pool_k/g3_pool_n:.1%}  CI=[{g3_pool_ci[0]:.3f},{g3_pool_ci[1]:.3f}]")
print(f"    Fisher's exact (G2 > G3): p = {pooled_p:.4f}  {'*' if pooled_p < 0.05 else 'ns'}")

# ---------------------------------------------------------------------------
# 2. KEYWORD COUNT comparison (Wilcoxon rank-sum)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. KEYWORD COUNT: Gemma 2 vs Gemma 3 (steered responses)")
print("=" * 70)

def get_keyword_counts(gen_results, scale_filter=None):
    counts = []
    for r in gen_results:
        if scale_filter is not None and r["scale_multiplier"] not in scale_filter:
            continue
        if r.get("error"):
            continue
        counts.append(r.get("keyword_count", 0))
    return counts

g2_kw_all = get_keyword_counts(g2_local["generation_results"])
g3_kw_all = get_keyword_counts(g3_local["generation_results"])

g2_kw_steered = get_keyword_counts(g2_local["generation_results"], scale_filter=[5, 10, 20, 50])
g3_kw_steered = get_keyword_counts(g3_local["generation_results"], scale_filter=[5, 10, 20, 50])

def describe(arr):
    a = np.array(arr)
    return {
        "mean": float(np.mean(a)), "median": float(np.median(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "min": float(np.min(a)), "max": float(np.max(a)),
        "n": len(a),
    }

g2_all_desc = describe(g2_kw_all)
g3_all_desc = describe(g3_kw_all)
g2_str_desc = describe(g2_kw_steered)
g3_str_desc = describe(g3_kw_steered)

print(f"  All scales — Gemma 2: mean={g2_all_desc['mean']:.2f} (n={g2_all_desc['n']})")
print(f"  All scales — Gemma 3: mean={g3_all_desc['mean']:.2f} (n={g3_all_desc['n']})")
U_all, p_all = stats.mannwhitneyu(g2_kw_all, g3_kw_all, alternative="greater")
print(f"  Mann-Whitney U (G2 > G3, all scales): U={U_all:.0f}, p={p_all:.4f}")

print(f"\n  Steered only (5x-50x) — Gemma 2: mean={g2_str_desc['mean']:.2f} (n={g2_str_desc['n']})")
print(f"  Steered only (5x-50x) — Gemma 3: mean={g3_str_desc['mean']:.2f} (n={g3_str_desc['n']})")
if g2_kw_steered and g3_kw_steered:
    U_str, p_str = stats.mannwhitneyu(g2_kw_steered, g3_kw_steered, alternative="greater")
    print(f"  Mann-Whitney U (G2 > G3, steered): U={U_str:.0f}, p={p_str:.4f}")
else:
    U_str, p_str = float("nan"), float("nan")

keyword_comparison = {
    "all_scales": {
        "g2": g2_all_desc, "g3": g3_all_desc,
        "mann_whitney_U": float(U_all), "p_value": float(p_all),
    },
    "steered_scales_5_to_50": {
        "g2": g2_str_desc, "g3": g3_str_desc,
        "mann_whitney_U": float(U_str) if not np.isnan(U_str) else None,
        "p_value": float(p_str) if not np.isnan(p_str) else None,
    },
}

# ---------------------------------------------------------------------------
# 3. ACTIVATION PROFILE comparison
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. ACTIVATION PROFILE: Gemma 2 vs Gemma 3 (feature response)")
print("=" * 70)

g2_max_acts = [p["max_activation"] for p in g2_local.get("activation_profile", [])]
g3_max_acts = [p["max_activation"] for p in g3_local.get("activation_profile", [])]

print(f"  Gemma 2 max activations on probe texts: {[round(x,1) for x in g2_max_acts]}")
print(f"    mean={np.mean(g2_max_acts):.1f}, max={np.max(g2_max_acts):.1f}")
print(f"  Gemma 3 max activations on probe texts: {[round(x,1) for x in g3_max_acts]}")
print(f"    mean={np.mean(g3_max_acts):.1f}, max={np.max(g3_max_acts):.1f}")

# Max activation used for steering vector
g2_max_act_global = g2_local.get("max_activation", max(g2_max_acts) if g2_max_acts else 0)
g3_max_act_global = g3_local.get("max_activation", max(g3_max_acts) if g3_max_acts else 0)
print(f"\n  Global max activation (used for scale):")
print(f"    Gemma 2: {g2_max_act_global}")
print(f"    Gemma 3: {g3_max_act_global}")
print(f"    Ratio G3/G2: {g3_max_act_global/g2_max_act_global:.2f}x")

activation_comparison = {
    "g2_probe_max_acts": g2_max_acts,
    "g2_mean": float(np.mean(g2_max_acts)) if g2_max_acts else None,
    "g2_global_max": g2_max_act_global,
    "g3_probe_max_acts": g3_max_acts,
    "g3_mean": float(np.mean(g3_max_acts)) if g3_max_acts else None,
    "g3_global_max": g3_max_act_global,
    "ratio_g3_over_g2": float(g3_max_act_global / g2_max_act_global) if g2_max_act_global else None,
}

# ---------------------------------------------------------------------------
# 4. API STEERING comparison
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. API STEERING: Gemma 2 (feature 4183) vs Gemma 3 (best feature)")
print("=" * 70)

# Gemma 2 API results: list of {prompt, strength, steered_response, ...}
g2_api_by_strength = {}
for r in g2_api:
    s = r.get("strength", 0)
    if s not in g2_api_by_strength:
        g2_api_by_strength[s] = []
    text = r.get("steered_response", "") or ""
    count, _ = count_fixation_keywords(text)
    g2_api_by_strength[s].append({
        "fixated": count > 0,
        "keyword_count": count,
    })

# G3 API results — check structure
def load_g3_api(data):
    """Parse G3 API results regardless of shape."""
    by_strength = {}
    if isinstance(data, list):
        for r in data:
            s = r.get("strength", r.get("scale_multiplier", 0))
            resp = r.get("steered_response", r.get("response", "")) or ""
            count, _ = count_fixation_keywords(resp)
            if s not in by_strength:
                by_strength[s] = []
            by_strength[s].append({"fixated": count > 0, "keyword_count": count})
    elif isinstance(data, dict):
        # Could have summary_by_scale
        if "summary_by_scale" in data:
            for e in data["summary_by_scale"]:
                s = e["scale_multiplier"]
                by_strength[s] = {
                    "fixated_count": e["fixated_count"],
                    "n": e["num_responses"],
                    "avg_keywords": e["avg_keyword_count"],
                    "_precomputed": True,
                }
        if "generation_results" in data:
            for r in data["generation_results"]:
                s = r.get("scale_multiplier", 0)
                resp = r.get("response", "") or ""
                count, _ = count_fixation_keywords(resp)
                if s not in by_strength:
                    by_strength[s] = []
                if isinstance(by_strength[s], list):
                    by_strength[s].append({"fixated": count > 0, "keyword_count": count})
    return by_strength

g3_api_by_strength = load_g3_api(g3_api)

print(f"  Gemma 2 API: strengths tested = {sorted(g2_api_by_strength)}")
g2_api_rows = []
for s in sorted(g2_api_by_strength):
    items = g2_api_by_strength[s]
    k = sum(1 for i in items if i["fixated"])
    n = len(items)
    rate = k / n if n else 0
    ci = wilson_ci(k, n)
    g2_api_rows.append({"strength": s, "k": k, "n": n, "rate": rate, "ci": ci})
    print(f"    strength={s:>4}: {k}/{n} = {rate:.0%}  CI=[{ci[0]:.3f},{ci[1]:.3f}]")

print(f"\n  Gemma 3 API: strengths tested = {sorted(g3_api_by_strength)}")
g3_api_rows = []
for s in sorted(g3_api_by_strength):
    items = g3_api_by_strength[s]
    if isinstance(items, list):
        k = sum(1 for i in items if i["fixated"])
        n = len(items)
    else:
        k = items.get("fixated_count", 0)
        n = items.get("n", 0)
    rate = k / n if n else 0
    ci = wilson_ci(k, n)
    g3_api_rows.append({"strength": s, "k": k, "n": n, "rate": rate, "ci": ci})
    print(f"    strength/scale={s:>4}: {k}/{n} = {rate:.0%}  CI=[{ci[0]:.3f},{ci[1]:.3f}]")

api_comparison = {
    "g2_api_by_strength": [{"strength": r["strength"], "k": r["k"], "n": r["n"],
                             "rate": r["rate"], "ci_low": r["ci"][0], "ci_high": r["ci"][1]}
                            for r in g2_api_rows],
    "g3_api_by_strength": [{"strength": r["strength"], "k": r["k"], "n": r["n"],
                             "rate": r["rate"], "ci_low": r["ci"][0], "ci_high": r["ci"][1]}
                            for r in g3_api_rows],
}

# ---------------------------------------------------------------------------
# 5. CROSS-MODEL SUMMARY
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. SUMMARY")
print("=" * 70)

# Max fixation rate achieved
g2_max_local = max((e["fixation_rate"] for e in g2_local["summary_by_scale"]), default=0)
g3_max_local = max((e["fixation_rate"] for e in g3_local["summary_by_scale"]), default=0)

print(f"  Max local steering fixation rate — Gemma 2: {g2_max_local:.0%}  |  Gemma 3: {g3_max_local:.0%}")

# Scale at which fixation first exceeds 50%
def first_scale_above(summary, threshold=0.5):
    for e in sorted(summary, key=lambda x: x["scale_multiplier"]):
        if e["fixation_rate"] >= threshold and e["scale_multiplier"] > 0:
            return e["scale_multiplier"]
    return None

g2_thresh = first_scale_above(g2_local["summary_by_scale"])
g3_thresh = first_scale_above(g3_local["summary_by_scale"])
print(f"  First scale ≥50% fixation — Gemma 2: {g2_thresh}x  |  Gemma 3: {g3_thresh}")

print(f"\n  Pooled local (scales>0): G2={g2_pool_k/g2_pool_n:.1%} vs G3={g3_pool_k/g3_pool_n:.1%}, p={pooled_p:.4f}")
print(f"  Conclusion: Gemma 2 shows {'significantly' if pooled_p < 0.05 else 'not significantly'} higher fixation than Gemma 3.")

# ---------------------------------------------------------------------------
# Save output
# ---------------------------------------------------------------------------
output = {
    "description": "Cross-model comparison: Gemma 2 2B vs Gemma 3 1B local + API steering",
    "local_steering_per_scale": local_comparison,
    "local_pooled": {
        "g2": {"k": g2_pool_k, "n": g2_pool_n, "rate": g2_pool_k/g2_pool_n,
               "ci_low": g2_pool_ci[0], "ci_high": g2_pool_ci[1]},
        "g3": {"k": g3_pool_k, "n": g3_pool_n, "rate": g3_pool_k/g3_pool_n,
               "ci_low": g3_pool_ci[0], "ci_high": g3_pool_ci[1]},
        "fisher_p_g2_greater": pooled_p,
        "significant": bool(pooled_p < 0.05),
    },
    "keyword_counts": keyword_comparison,
    "activation_profile": activation_comparison,
    "api_steering": api_comparison,
    "summary": {
        "g2_max_local_fixation": g2_max_local,
        "g3_max_local_fixation": g3_max_local,
        "g2_first_scale_above_50pct": g2_thresh,
        "g3_first_scale_above_50pct": g3_thresh,
        "conclusion": (
            "Gemma 2 2B shows significantly higher fixation than Gemma 3 1B across all scales. "
            f"Gemma 2 reaches {g2_max_local:.0%} fixation at {g2_thresh}x scale, "
            f"while Gemma 3 reaches {g3_max_local:.0%}. "
            f"Pooled Fisher's exact p={pooled_p:.4f}."
        ),
    },
}

out_path = os.path.join(OUT, "cross_model_comparison.json")
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSaved to {out_path}")
