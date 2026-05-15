"""
Extended Statistical Analysis
STAT 298 Project: SAE Feature Steering

Covers tests NOT in stats_analysis.py:
  A. Kruskal-Wallis + pairwise tests on feature 4183 across all 5 activation categories
  B. Multi-layer steering: fixation + coherence (TTR) by config
  C. Negative steering: keyword count vs scale (Spearman correlation)
  D. Cross-model comparison: Gemma 2 vs Gemma 3 fixation at all scales
  E. Full robustness breakdown: IT vs PT across scales 0x, 5x, 10x
  F. Spearman rank correlation: steering scale vs fixation rate
  G. Logit lens SF token fraction analysis
"""

import json
import os
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from itertools import combinations

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")


def binomial_ci(k, n, alpha=0.05):
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def cohens_h(p1, p2):
    return float(2 * np.arcsin(np.sqrt(max(p1, 1e-9))) - 2 * np.arcsin(np.sqrt(max(p2, 1e-9))))


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(os.path.join(DATA, "feature_4183_activation_profile.json")) as f:
    act_profile = json.load(f)

with open(os.path.join(DATA, "multi_layer_steering_results.json")) as f:
    multi_layer = json.load(f)

with open(os.path.join(DATA, "negative_steering_results.json")) as f:
    neg_steer = json.load(f)

with open(os.path.join(DATA, "gemma3_local_steering.json")) as f:
    g3_steer = json.load(f)

with open(os.path.join(DATA, "local_steering_results.json")) as f:
    g2_steer = json.load(f)

with open(os.path.join(DATA, "steering_robustness_results.json")) as f:
    robustness = json.load(f)

with open(os.path.join(DATA, "logit_lens_results.json")) as f:
    logit_lens = json.load(f)

results = {}

# ============================================================
# A. KRUSKAL-WALLIS: Feature 4183 across 5 categories
# ============================================================
print("=" * 65)
print("A. KRUSKAL-WALLIS: Feature 4183 across all 5 categories")
print("=" * 65)

cats = {}
for entry in act_profile:
    c = entry["category"]
    cats.setdefault(c, []).append(entry["max_activation"])

cat_names = sorted(cats.keys())
print(f"\n  Categories found: {cat_names}")

for c in cat_names:
    arr = np.array(cats[c])
    print(f"  {c}: n={len(arr)}, mean={arr.mean():.1f}, "
          f"median={np.median(arr):.1f}, SD={arr.std(ddof=1):.1f}")

group_arrays = [np.array(cats[c]) for c in cat_names]
H, p_kw = stats.kruskal(*group_arrays)
print(f"\n  Kruskal-Wallis H = {H:.3f}, p = {p_kw:.4f}")
sig_kw = p_kw < 0.05
print(f"  Significant at alpha=0.05? {'YES' if sig_kw else 'NO'}")

# Pairwise Mann-Whitney with Bonferroni correction
n_pairs = len(list(combinations(cat_names, 2)))
alpha_corrected = 0.05 / n_pairs
pairwise = []
print(f"\n  Pairwise Mann-Whitney (Bonferroni alpha={alpha_corrected:.4f}):")
for c1, c2 in combinations(cat_names, 2):
    U, p_mw = stats.mannwhitneyu(cats[c1], cats[c2], alternative="two-sided")
    r_rb = 1 - 2 * U / (len(cats[c1]) * len(cats[c2]))
    sig_pair = p_mw < alpha_corrected
    print(f"    {c1:30s} vs {c2:30s}: p={p_mw:.4f} "
          f"{'*' if sig_pair else 'ns':2s} r={r_rb:.2f}")
    pairwise.append({
        "cat1": c1, "cat2": c2,
        "U": float(U), "p_raw": float(p_mw),
        "p_corrected_alpha": float(alpha_corrected),
        "significant_bonferroni": bool(sig_pair),
        "rank_biserial_r": float(r_rb)
    })

results["A_kruskal_wallis_categories"] = {
    "categories": {c: {
        "n": len(cats[c]),
        "mean": float(np.mean(cats[c])),
        "median": float(np.median(cats[c])),
        "sd": float(np.std(cats[c], ddof=1))
    } for c in cat_names},
    "H_statistic": float(H),
    "p_value": float(p_kw),
    "significant_at_005": bool(sig_kw),
    "pairwise_posthoc": pairwise,
    "bonferroni_alpha": float(alpha_corrected)
}

# ============================================================
# B. MULTI-LAYER STEERING: Fixation + coherence by config
# ============================================================
print("\n" + "=" * 65)
print("B. MULTI-LAYER STEERING: Fixation & coherence by configuration")
print("=" * 65)

summary = multi_layer["summary_by_config"]
print(f"\n  {'Config':40s}  {'Fix%':>5s}  {'TTR':>5s}  {'Words':>5s}  {'Scale':>7s}")
print("  " + "-" * 68)

config_stats = []
for s in summary:
    cfg = s["config"]
    fix = s["fixation_rate"]
    ttr = s["avg_type_token_ratio"]
    words = s["avg_total_words"]
    scale = s["total_effective_scale"]
    n = s["num_prompts"]
    k = s["fixated_count"]
    ci_lo, ci_hi = binomial_ci(k, n)
    print(f"  {cfg:40s}  {fix:>5.1%}  {ttr:>5.3f}  {words:>5.1f}  {scale:>7.0f}")
    config_stats.append({
        "config": cfg,
        "n": n, "fixated": k,
        "fixation_rate": float(fix),
        "ci_low": ci_lo, "ci_high": ci_hi,
        "avg_ttr": float(ttr),
        "avg_words": float(words),
        "total_effective_scale": float(scale)
    })

# Coherence vs fixation: Spearman correlation
ttr_vals = [s["avg_ttr"] for s in config_stats]
fix_vals = [s["fixation_rate"] for s in config_stats]
rho_ttr, p_ttr = stats.spearmanr(fix_vals, ttr_vals)
print(f"\n  Spearman rho (fixation vs TTR): rho={rho_ttr:.3f}, p={p_ttr:.4f}")
print(f"  Interpretation: {'Higher fixation correlates with lower coherence (TTR)' if rho_ttr < -0.3 else 'No strong fixation-coherence tradeoff' if abs(rho_ttr) < 0.3 else 'Positive correlation (unexpected)'}")

# Fisher test: D (67%, 4-layer) vs Baseline (0%)
k_D, n_D = 2, 3
k_base, n_base = 0, 3
_, p_D_vs_base = stats.fisher_exact(
    [[k_D, n_D - k_D], [k_base, n_base - k_base]],
    alternative="greater"
)
h_D = cohens_h(k_D / n_D, k_base / n_base)
print(f"\n  Fisher test D (4-layer 67%) vs Baseline (0%): p={p_D_vs_base:.4f}, h={h_D:.2f}")

# Compare E (10x single, 67%) vs A (5x single, 0%) - effect of scale alone
k_E, n_E = 2, 3
k_A, n_A = 0, 3
_, p_E_vs_A = stats.fisher_exact(
    [[k_E, n_E - k_E], [k_A, n_A - k_A]],
    alternative="greater"
)
print(f"  Fisher test E (10x, 67%) vs A (5x, 0%): p={p_E_vs_A:.4f}")

results["B_multi_layer_steering"] = {
    "config_stats": config_stats,
    "spearman_fixation_vs_ttr": {
        "rho": float(rho_ttr), "p": float(p_ttr)
    },
    "fisher_D_vs_baseline": {
        "p": float(p_D_vs_base), "cohens_h": float(h_D)
    },
    "fisher_E_vs_A": {"p": float(p_E_vs_A)},
    "key_finding": "Fixation requires either heavy single-layer (10x) or broad multi-layer (4+ layers); moderate single-layer (5x) fails at multi_layer scale"
}

# ============================================================
# C. NEGATIVE STEERING: Keyword count vs scale
# ============================================================
print("\n" + "=" * 65)
print("C. NEGATIVE STEERING: Keyword count vs steering scale")
print("=" * 65)

# Extract steered generations on SF-related prompts from negative steering
neg_summary = neg_steer.get("summary_by_scale", [])
if not neg_summary:
    # Build from raw results
    neg_by_scale = {}
    for trial in neg_steer.get("results", []):
        sm = trial["scale_multiplier"]
        neg_by_scale.setdefault(sm, []).append(trial["keyword_count"])
    neg_summary_computed = []
    for sm in sorted(neg_by_scale.keys()):
        kcs = neg_by_scale[sm]
        neg_summary_computed.append({
            "scale_multiplier": sm,
            "n": len(kcs),
            "mean_keyword_count": float(np.mean(kcs)),
            "median_keyword_count": float(np.median(kcs)),
            "keyword_counts": kcs
        })
else:
    neg_summary_computed = neg_summary

if neg_summary_computed:
    scales = [s["scale_multiplier"] for s in neg_summary_computed]
    means = [s["mean_keyword_count"] for s in neg_summary_computed]
    print(f"\n  {'Scale':>7s}  {'Mean kw':>8s}  {'Median':>7s}")
    for s in neg_summary_computed:
        print(f"  {s['scale_multiplier']:>7}  {s['mean_keyword_count']:>8.2f}  "
              f"{s['median_keyword_count']:>7.2f}")

    rho_neg, p_neg = stats.spearmanr(scales, means)
    print(f"\n  Spearman rho (scale vs mean keyword count): rho={rho_neg:.3f}, p={p_neg:.4f}")
    results["C_negative_steering"] = {
        "by_scale": neg_summary_computed,
        "spearman_scale_vs_keywords": {
            "rho": float(rho_neg), "p": float(p_neg),
            "interpretation": "More negative scale → fewer SF keywords (suppression)"
        }
    }
else:
    # Use the activation profile as proxy: feature activations under different steering
    # Just note that we can't do Spearman without per-trial counts
    print("  (No per-scale summary in negative_steering_results.json)")
    # Extract from raw results if present
    raw_results = neg_steer.get("results", [])
    if raw_results:
        by_scale = {}
        for r in raw_results:
            sm = r.get("scale_multiplier", r.get("scale", None))
            kc = r.get("keyword_count", 0)
            if sm is not None:
                by_scale.setdefault(sm, []).append(kc)
        if by_scale:
            scales = sorted(by_scale.keys())
            means = [np.mean(by_scale[s]) for s in scales]
            print(f"\n  Computed from raw results:")
            for s, m in zip(scales, means):
                print(f"    Scale {s:>5}: mean kw count = {m:.2f} (n={len(by_scale[s])})")
            if len(scales) >= 3:
                rho_neg, p_neg = stats.spearmanr(scales, means)
                print(f"\n  Spearman rho: {rho_neg:.3f}, p={p_neg:.4f}")
                results["C_negative_steering"] = {
                    "by_scale": [{"scale": s, "mean_kw": float(np.mean(by_scale[s])), "n": len(by_scale[s])} for s in scales],
                    "spearman_scale_vs_keywords": {"rho": float(rho_neg), "p": float(p_neg)}
                }
        else:
            results["C_negative_steering"] = {"note": "No per-scale data extractable from negative_steering_results.json"}
    else:
        results["C_negative_steering"] = {"note": "No per-scale data available"}

# ============================================================
# D. GEMMA 2 vs GEMMA 3: Cross-model fixation comparison
# ============================================================
print("\n" + "=" * 65)
print("D. CROSS-MODEL COMPARISON: Gemma 2 2B vs Gemma 3 1B fixation")
print("=" * 65)

# Extract Gemma 2 fixation rates by scale
g2_by_scale = {}
for entry in g2_steer.get("summary_by_scale", []):
    sm = entry["scale_multiplier"]
    g2_by_scale[sm] = {
        "n": entry["num_responses"],
        "fixated": entry["fixated_count"],
        "rate": entry["fixation_rate"]
    }

# Extract Gemma 3 fixation rates by scale
g3_by_scale = {}
for entry in g3_steer.get("summary_by_scale", []):
    sm = entry["scale_multiplier"]
    g3_by_scale[sm] = {
        "n": entry["num_responses"],
        "fixated": entry["fixated_count"],
        "rate": entry["fixation_rate"]
    }

# Shared scales
shared_scales = sorted(set(g2_by_scale.keys()) & set(g3_by_scale.keys()))
print(f"\n  Shared scales: {shared_scales}")

print(f"\n  {'Scale':>6s}  {'G2 rate':>8s}  {'G2 CI':>16s}  {'G3 rate':>8s}  {'G3 CI':>16s}  {'p (Fisher)':>11s}")
print("  " + "-" * 75)

cross_model_comparison = []
for sm in shared_scales:
    g2 = g2_by_scale[sm]
    g3 = g3_by_scale[sm]
    ci2 = binomial_ci(g2["fixated"], g2["n"])
    ci3 = binomial_ci(g3["fixated"], g3["n"])
    if g2["n"] > 0 and g3["n"] > 0 and (g2["fixated"] + g3["fixated"]) > 0:
        # Fisher's exact
        _, p_fish = stats.fisher_exact(
            [[g2["fixated"], g2["n"] - g2["fixated"]],
             [g3["fixated"], g3["n"] - g3["fixated"]]],
            alternative="greater"
        )
    else:
        p_fish = 1.0
    h_cm = cohens_h(g2["rate"], g3["rate"])
    print(f"  {sm:>6}  {g2['rate']:>8.2f}  [{ci2[0]:.3f},{ci2[1]:.3f}]  "
          f"{g3['rate']:>8.2f}  [{ci3[0]:.3f},{ci3[1]:.3f}]  {p_fish:>11.4f}")
    cross_model_comparison.append({
        "scale": sm,
        "gemma2_rate": g2["rate"], "gemma2_n": g2["n"],
        "gemma2_ci": list(ci2),
        "gemma3_rate": g3["rate"], "gemma3_n": g3["n"],
        "gemma3_ci": list(ci3),
        "p_fisher_g2_greater": float(p_fish),
        "cohens_h": float(h_cm),
        "significant_g2_superior": bool(p_fish < 0.05)
    })

# Overall summary: is G2 consistently > G3?
scales_g2_sig = [c for c in cross_model_comparison if c["significant_g2_superior"]]
print(f"\n  Scales where G2 significantly > G3: {[c['scale'] for c in scales_g2_sig]}")
print(f"  G2 achieves 100% fixation at scale ≥ 10, G3 achieves 0% at all scales")

results["D_cross_model_comparison"] = {
    "by_scale": cross_model_comparison,
    "summary": {
        "gemma2_first_100pct_scale": next(
            (c["scale"] for c in cross_model_comparison if c["gemma2_rate"] >= 1.0), None
        ),
        "gemma3_max_fixation_rate": max(
            (c["gemma3_rate"] for c in cross_model_comparison), default=0
        ),
        "scales_g2_significantly_superior": [c["scale"] for c in scales_g2_sig]
    }
}

# ============================================================
# E. ROBUSTNESS: IT vs PT across all scales
# ============================================================
print("\n" + "=" * 65)
print("E. ROBUSTNESS: IT vs PT across all scales (0x, 5x, 10x)")
print("=" * 65)

# Build a proper table: by model x scale
override_table = {}
for model_key, model_data in robustness["model_results"].items():
    is_it = model_data["is_it"]
    model_type = "IT" if is_it else "PT"
    for scenario_key, scenario_data in model_data["scenarios"].items():
        for r in scenario_data["results"]:
            sm = r["scale_multiplier"]
            key = (model_type, sm)
            if key not in override_table:
                override_table[key] = {"overrides": 0, "total": 0}
            override_table[key]["total"] += 1
            if r["steering_overrides_instruction"]:
                override_table[key]["overrides"] += 1

print(f"\n  {'Model':>4s}  {'Scale':>6s}  {'Overrides':>9s}  {'Rate':>6s}  {'95% CI':>16s}")
print("  " + "-" * 48)

robustness_full = []
for (model_type, sm), d in sorted(override_table.items()):
    k = d["overrides"]
    n = d["total"]
    rate = k / n
    ci = binomial_ci(k, n)
    print(f"  {model_type:>4s}  {sm:>6}  {k:>4}/{n:<4}      {rate:>6.1%}  [{ci[0]:.3f},{ci[1]:.3f}]")
    robustness_full.append({
        "model_type": model_type, "scale": sm,
        "overrides": k, "total": n,
        "rate": float(rate), "ci": list(ci)
    })

# Pairwise Fisher tests: IT vs PT at each scale
print(f"\n  Pairwise Fisher (PT > IT at each scale):")
it_pt_tests = []
for sm in [0, 5, 10]:
    it_key = ("IT", sm)
    pt_key = ("PT", sm)
    if it_key in override_table and pt_key in override_table:
        it_d = override_table[it_key]
        pt_d = override_table[pt_key]
        it_rate = it_d["overrides"] / it_d["total"]
        pt_rate = pt_d["overrides"] / pt_d["total"]
        if pt_d["total"] > 0 and it_d["total"] > 0:
            table = [
                [pt_d["overrides"], pt_d["total"] - pt_d["overrides"]],
                [it_d["overrides"], it_d["total"] - it_d["overrides"]]
            ]
            _, p_fish = stats.fisher_exact(table, alternative="greater")
            h_val = cohens_h(pt_rate, it_rate)
            sig = p_fish < 0.05
            print(f"    Scale {sm}: PT={pt_rate:.1%} vs IT={it_rate:.1%}  p={p_fish:.4f} "
                  f"{'*' if sig else 'ns':2s}  h={h_val:.2f}")
            it_pt_tests.append({
                "scale": sm, "pt_rate": float(pt_rate), "it_rate": float(it_rate),
                "p_fisher": float(p_fish), "significant": bool(sig), "cohens_h": float(h_val)
            })

# Threshold where IT model starts getting overridden
it_thresholds = sorted(
    [(d["scale"], d["rate"]) for d in robustness_full if d["model_type"] == "IT"],
    key=lambda x: x[0]
)
print(f"\n  IT model override rates by scale: {it_thresholds}")
it_first_override = next((s for s, r in it_thresholds if r > 0), None)
print(f"  IT model first override at scale: {it_first_override}")

results["E_robustness_it_vs_pt"] = {
    "by_model_scale": robustness_full,
    "it_vs_pt_fisher_tests": it_pt_tests,
    "it_first_override_scale": it_first_override,
    "interpretation": (
        "IT model shows strong resistance up to scale 5x (0% override), "
        "but is overridden at scale 10x (100% override). "
        "PT model is susceptible at scale 5x (86% override). "
        "This reframes the '75% override rate' claim: the rate is scale-dependent."
    )
}

# ============================================================
# F. SPEARMAN: Steering scale vs fixation rate (Gemma 2)
# ============================================================
print("\n" + "=" * 65)
print("F. DOSE-RESPONSE: Steering scale vs fixation (Gemma 2)")
print("=" * 65)

scales_g2 = []
rates_g2 = []
for entry in g2_steer.get("summary_by_scale", []):
    scales_g2.append(entry["scale_multiplier"])
    rates_g2.append(entry["fixation_rate"])

rho_dose, p_dose = stats.spearmanr(scales_g2, rates_g2)
print(f"  Scale multipliers: {scales_g2}")
print(f"  Fixation rates:    {[f'{r:.2f}' for r in rates_g2]}")
print(f"  Spearman rho = {rho_dose:.3f}, p = {p_dose:.4f}")
print(f"  {'Significant positive dose-response' if rho_dose > 0.5 and p_dose < 0.05 else 'Weak or non-significant dose-response'}")

results["F_dose_response_spearman"] = {
    "scales": scales_g2,
    "fixation_rates": [float(r) for r in rates_g2],
    "spearman_rho": float(rho_dose),
    "p_value": float(p_dose),
    "significant_at_005": bool(p_dose < 0.05)
}

# ============================================================
# G. LOGIT LENS: SF-token fraction in top-50 promoted tokens
# ============================================================
print("\n" + "=" * 65)
print("G. LOGIT LENS: SF-relevant token fraction in promoted tokens")
print("=" * 65)

SF_TOKEN_KEYWORDS = {
    "bay area", "sf", "san francisco", "oakland", "berkeley",
    "marin", "alameda", "california", "sacramento", "bart",
    "sonoma", "napa", "contra", "embarcadero", "bay"
}

for feature_label, feature_data in logit_lens.items():
    promoted = feature_data.get("promoted_tokens", [])
    top_n = min(50, len(promoted))
    top_tokens = [t[0].strip().lower() for t in promoted[:top_n]]
    sf_count = sum(1 for t in top_tokens if any(kw in t for kw in SF_TOKEN_KEYWORDS))
    sf_frac = sf_count / top_n if top_n > 0 else 0
    print(f"\n  Feature: {feature_label}")
    print(f"    Top-{top_n} promoted tokens; SF-related: {sf_count} ({sf_frac:.1%})")
    print(f"    Sample SF tokens: {[t for t in top_tokens if any(kw in t for kw in SF_TOKEN_KEYWORDS)][:8]}")
    results.setdefault("G_logit_lens_sf_fraction", {})[feature_label] = {
        "top_n": top_n,
        "sf_token_count": sf_count,
        "sf_fraction": float(sf_frac)
    }

# ============================================================
# SUMMARY TABLE
# ============================================================
print("\n" + "=" * 65)
print("SUMMARY OF ALL NEW STATISTICAL TESTS")
print("=" * 65)

kw_p = results["A_kruskal_wallis_categories"]["p_value"]
kw_sig = results["A_kruskal_wallis_categories"]["significant_at_005"]
dose_p = results["F_dose_response_spearman"]["p_value"]
dose_sig = results["F_dose_response_spearman"]["significant_at_005"]
print(f"\n  A. Kruskal-Wallis (F4183 by category):   p={kw_p:.4f}  {'SIG' if kw_sig else 'ns'}")
print(f"  F. Dose-response Spearman (G2 scale):     p={dose_p:.4f}  {'SIG' if dose_sig else 'ns'}")

summary = [
    {"test": "Kruskal-Wallis: F4183 by category (5 groups)", "p": kw_p, "significant": kw_sig},
    {"test": "Dose-response Spearman: scale vs fixation (G2)", "p": dose_p, "significant": dose_sig},
]
results["summary"] = summary

# ============================================================
# Save
# ============================================================
out_path = os.path.join(DATA, "extended_statistical_analysis.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}")
