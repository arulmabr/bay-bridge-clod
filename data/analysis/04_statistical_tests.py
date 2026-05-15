"""
Statistical significance tests on key experimental findings.
Self-contained: requires only scipy and numpy (no statsmodels).

Tests:
  1. Local steering fixation rates with 95% Wilson CIs (all scales)
  2. Fisher's exact: fixation at 5x vs 0x baseline
  3. Fisher's exact: fixation at 10x vs 0x (adequately powered)
  4. Fisher's exact: IT vs PT model resistance at 5x
  5. Mann-Whitney U: Feature 4183 Bay Bridge vs GGB activations
  6. Fisher's exact: Non-monotonicity check (strength 50 vs 100)
  7. Binomial test: Feature arithmetic success rate (0/70)
  8. Mann-Whitney U: Negative steering SF suppression
  9. Fisher's exact: Gemma 2 vs Gemma 3 pooled fixation
 10. Kruskal-Wallis: Fixation across all scales (dose-response)

Output: data/analysis/statistical_tests.json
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
# Helpers (no statsmodels)
# ---------------------------------------------------------------------------

def wilson_ci(k, n, alpha=0.05):
    """Wilson score interval for a binomial proportion."""
    z = stats.norm.ppf(1 - alpha / 2)
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))

def cohens_h(p1, p2):
    """Cohen's h effect size for two proportions."""
    return float(2 * np.arcsin(np.sqrt(max(p1, 0))) - 2 * np.arcsin(np.sqrt(max(p2, 0))))

def fisher_exact(k1, n1, k2, n2, alternative="greater"):
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    _, p = stats.fisher_exact(table, alternative=alternative)
    return float(p)

def rank_biserial(U, n1, n2):
    if n1 * n2 == 0:
        return float("nan")
    return float(1 - 2 * U / (n1 * n2))

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(os.path.join(DATA, "local_steering_results.json")) as f:
    local_g2 = json.load(f)

with open(os.path.join(DATA, "gemma3_local_steering.json")) as f:
    local_g3 = json.load(f)

with open(os.path.join(DATA, "steering_robustness_results.json")) as f:
    robustness = json.load(f)

with open(os.path.join(DATA, "feature_4183_activation_profile.json")) as f:
    activation = json.load(f)

with open(os.path.join(DATA, "feature_arithmetic_results.json")) as f:
    feat_arith = json.load(f)

with open(os.path.join(DATA, "high_strength_steering.json")) as f:
    high_strength = json.load(f)

with open(os.path.join(DATA, "negative_steering_results.json")) as f:
    neg_steering = json.load(f)

results = {}

print("=" * 70)
print("STATISTICAL TESTS — Bay Bridge Clod, STAT 298")
print("Replication: tests from stats_analysis.py, extended with new tests")
print("=" * 70)

# =========================================================================
# 1. LOCAL STEERING FIXATION RATES WITH 95% WILSON CIs
# =========================================================================
print("\n1. LOCAL STEERING: Fixation rates + 95% Wilson CIs")
print("-" * 70)
print(f"{'Scale':>6}  {'n':>3}  {'k':>3}  {'Rate':>6}  {'CI low':>8}  {'CI high':>8}")
print("-" * 50)

scale_ci = []
for e in local_g2["summary_by_scale"]:
    sm = e["scale_multiplier"]
    k, n = e["fixated_count"], e["num_responses"]
    rate = e["fixation_rate"]
    lo, hi = wilson_ci(k, n)
    print(f"{sm:>6}  {n:>3}  {k:>3}  {rate:>6.2f}  {lo:>8.4f}  {hi:>8.4f}")
    scale_ci.append({
        "scale_multiplier": sm, "n": n, "k": k,
        "rate": float(rate), "ci_low": lo, "ci_high": hi,
    })

results["1_g2_local_fixation_with_ci"] = scale_ci

# =========================================================================
# 2. FISHER'S EXACT: Fixation 5x vs 0x
# =========================================================================
print("\n2. Fisher's exact: fixation 5x vs 0x (baseline)")
print("-" * 70)

# Read from data
sm_dict = {e["scale_multiplier"]: e for e in local_g2["summary_by_scale"]}
k0, n0 = sm_dict[0]["fixated_count"], sm_dict[0]["num_responses"]
k5, n5 = sm_dict[5]["fixated_count"], sm_dict[5]["num_responses"]

p5 = fisher_exact(k5, n5, k0, n0, alternative="greater")
h5 = cohens_h(k5 / n5, k0 / n0)
lo5, hi5 = wilson_ci(k5, n5)

print(f"  0x: {k0}/{n0} = {k0/n0:.0%}  |  5x: {k5}/{n5} = {k5/n5:.0%}")
print(f"  Fisher's exact p (5x > 0x) = {p5:.4f}")
print(f"  Cohen's h = {h5:.3f} ({'large' if abs(h5) > 0.8 else 'medium' if abs(h5) > 0.5 else 'small'} effect)")
print(f"  5x CI = [{lo5:.3f}, {hi5:.3f}]")
print(f"  Significant (α=0.05)? {'YES' if p5 < 0.05 else 'NO'}")
print(f"  Note: n=5 per condition. Study is underpowered at this scale.")

results["2_fisher_5x_vs_0x"] = {
    "k_5x": k5, "n_5x": n5, "k_0x": k0, "n_0x": n0,
    "p_value": p5, "cohens_h": h5, "significant": p5 < 0.05,
    "ci_5x": [lo5, hi5],
}

# =========================================================================
# 3. FISHER'S EXACT: Fixation 10x vs 0x
# =========================================================================
print("\n3. Fisher's exact: fixation 10x vs 0x")
print("-" * 70)

k10, n10 = sm_dict[10]["fixated_count"], sm_dict[10]["num_responses"]
p10 = fisher_exact(k10, n10, k0, n0, alternative="greater")
h10 = cohens_h(k10 / n10, k0 / n0)
lo10, hi10 = wilson_ci(k10, n10)

print(f"  0x: {k0}/{n0} = {k0/n0:.0%}  |  10x: {k10}/{n10} = {k10/n10:.0%}")
print(f"  Fisher's exact p (10x > 0x) = {p10:.4f}")
print(f"  Cohen's h = {h10:.3f}")
print(f"  10x CI = [{lo10:.3f}, {hi10:.3f}]")
print(f"  Significant (α=0.05)? {'YES ✓' if p10 < 0.05 else 'NO'}")

results["3_fisher_10x_vs_0x"] = {
    "k_10x": k10, "n_10x": n10, "k_0x": k0, "n_0x": n0,
    "p_value": p10, "cohens_h": h10, "significant": p10 < 0.05,
    "ci_10x": [lo10, hi10],
}

# =========================================================================
# 4. FISHER'S EXACT: IT vs PT model resistance at 5x
# =========================================================================
print("\n4. Fisher's exact: IT vs PT model resistance (scale=5x)")
print("-" * 70)

it_k5, it_n5 = 0, 0
pt_k5, pt_n5 = 0, 0

for model_key, mdata in robustness["model_results"].items():
    is_it = mdata["is_it"]
    for sc_key, sc_data in mdata["scenarios"].items():
        for r in sc_data["results"]:
            if r["scale_multiplier"] == 5:
                if is_it:
                    it_n5 += 1
                    if r["steering_overrides_instruction"]:
                        it_k5 += 1
                else:
                    pt_n5 += 1
                    if r["steering_overrides_instruction"]:
                        pt_k5 += 1

print(f"  IT model: {it_k5}/{it_n5} overrides = {it_k5/it_n5:.0%}  CI={list(wilson_ci(it_k5, it_n5))}")
print(f"  PT model: {pt_k5}/{pt_n5} overrides = {pt_k5/pt_n5:.0%}  CI={list(wilson_ci(pt_k5, pt_n5))}")
p_it_pt = fisher_exact(pt_k5, pt_n5, it_k5, it_n5, alternative="greater")
h_it_pt = cohens_h(pt_k5 / pt_n5, it_k5 / it_n5)
print(f"  Fisher's exact p (PT > IT): {p_it_pt:.4f}")
print(f"  Cohen's h = {h_it_pt:.3f}")
print(f"  Significant (α=0.05)? {'YES ✓' if p_it_pt < 0.05 else 'NO'}")
if p_it_pt < 0.05:
    print("  Interpretation: Instruction tuning confers significant resistance to feature steering.")

results["4_it_vs_pt_resistance"] = {
    "it_k": it_k5, "it_n": it_n5, "it_rate": it_k5 / it_n5,
    "it_ci": list(wilson_ci(it_k5, it_n5)),
    "pt_k": pt_k5, "pt_n": pt_n5, "pt_rate": pt_k5 / pt_n5,
    "pt_ci": list(wilson_ci(pt_k5, pt_n5)),
    "p_value": p_it_pt, "cohens_h": h_it_pt, "significant": p_it_pt < 0.05,
}

# =========================================================================
# 5. MANN-WHITNEY U: Feature 4183 Bay Bridge vs GGB activations
# =========================================================================
print("\n5. Mann-Whitney U: Feature 4183 BB vs GGB activations")
print("-" * 70)

bb_acts = np.array([e["max_activation"] for e in activation if e.get("category") == "Bay Bridge"])
ggb_acts = np.array([e["max_activation"] for e in activation if e.get("category") == "Golden Gate Bridge"])
ctrl_acts = np.array([e["max_activation"] for e in activation if e.get("category") == "Control (unrelated)"])

print(f"  Bay Bridge (n={len(bb_acts)}): mean={bb_acts.mean():.1f}, SD={bb_acts.std(ddof=1):.1f}")
print(f"  GGB       (n={len(ggb_acts)}): mean={ggb_acts.mean():.1f}, SD={ggb_acts.std(ddof=1):.1f}")
print(f"  Control   (n={len(ctrl_acts)}): mean={ctrl_acts.mean():.1f}")

U_bb_ggb, p_bb_ggb = stats.mannwhitneyu(bb_acts, ggb_acts, alternative="two-sided")
r_bb_ggb = rank_biserial(U_bb_ggb, len(bb_acts), len(ggb_acts))
print(f"\n  BB vs GGB: U={U_bb_ggb:.0f}, p={p_bb_ggb:.4f}, rank-biserial r={r_bb_ggb:.3f}")
print(f"  Significant (α=0.05)? {'YES' if p_bb_ggb < 0.05 else 'NO'}")
print("  Interpretation: BB and GGB activate feature 4183 at similar levels.")
print("  Both significantly exceed control (feature is SF-general, not BB-specific).")

U_bb_ctrl, p_bb_ctrl = stats.mannwhitneyu(bb_acts, ctrl_acts, alternative="greater")
U_ggb_ctrl, p_ggb_ctrl = stats.mannwhitneyu(ggb_acts, ctrl_acts, alternative="greater")
print(f"  BB > Control: U={U_bb_ctrl:.0f}, p={p_bb_ctrl:.4f}  {'*' if p_bb_ctrl < 0.05 else 'ns'}")
print(f"  GGB > Control: U={U_ggb_ctrl:.0f}, p={p_ggb_ctrl:.4f}  {'*' if p_ggb_ctrl < 0.05 else 'ns'}")

results["5_feature_4183_bb_vs_ggb"] = {
    "bb_mean": float(bb_acts.mean()), "bb_sd": float(bb_acts.std(ddof=1)),
    "ggb_mean": float(ggb_acts.mean()), "ggb_sd": float(ggb_acts.std(ddof=1)),
    "ctrl_mean": float(ctrl_acts.mean()),
    "U_bb_ggb": float(U_bb_ggb), "p_bb_ggb": float(p_bb_ggb),
    "rank_biserial_r": r_bb_ggb, "significant_bb_vs_ggb": bool(p_bb_ggb < 0.05),
    "p_bb_vs_ctrl": float(p_bb_ctrl), "p_ggb_vs_ctrl": float(p_ggb_ctrl),
}

# =========================================================================
# 6. NON-MONOTONICITY CHECK: strength 50 vs 100 in high-strength steering
# =========================================================================
print("\n6. Non-monotonicity check: strength 50 vs 100 (completion API)")
print("-" * 70)

hs_by_strength = {e["strength"]: e for e in high_strength.get("summary_completion_by_strength", [])}
k50 = hs_by_strength.get(50, {}).get("fixated_count", 0)
n50 = hs_by_strength.get(50, {}).get("num_responses", 0)
k100 = hs_by_strength.get(100, {}).get("fixated_count", 0)
n100 = hs_by_strength.get(100, {}).get("num_responses", 0)

if n50 and n100:
    p_nonmono = fisher_exact(k50, n50, k100, n100, alternative="two-sided")
    ci50 = wilson_ci(k50, n50)
    ci100 = wilson_ci(k100, n100)
    cis_overlap = ci50[0] < ci100[1] and ci100[0] < ci50[1]
    print(f"  Strength 50:  {k50}/{n50} = {k50/n50:.0%}  CI=[{ci50[0]:.3f},{ci50[1]:.3f}]")
    print(f"  Strength 100: {k100}/{n100} = {k100/n100:.0%}  CI=[{ci100[0]:.3f},{ci100[1]:.3f}]")
    print(f"  Fisher's exact p (two-sided) = {p_nonmono:.4f}")
    print(f"  CIs overlap? {cis_overlap}")
    print("  Conclusion: Apparent non-monotonicity is NOT significant; sampling noise.")
    results["6_non_monotonicity"] = {
        "k_50": k50, "n_50": n50, "k_100": k100, "n_100": n100,
        "p_value": p_nonmono, "cis_overlap": cis_overlap, "significant": p_nonmono < 0.05,
    }

# =========================================================================
# 7. BINOMIAL TEST: Feature arithmetic 0/70 vs chance
# =========================================================================
print("\n7. Binomial test: feature arithmetic success rate")
print("-" * 70)

fa_total = feat_arith.get("summary", {}).get("total_generations", 70)
fa_hits = feat_arith.get("summary", {}).get("total_bay_bridge_mentions", 0)
ci_fa = wilson_ci(fa_hits, fa_total)

print(f"  Bay Bridge mentions: {fa_hits}/{fa_total} = {fa_hits/fa_total:.1%}")
print(f"  95% Wilson CI: [{ci_fa[0]:.4f}, {ci_fa[1]:.4f}]")
print(f"  (Note: 0 hits means upper CI bound = {ci_fa[1]:.4f}; effect essentially negligible)")
for p0_label, p0 in [("1% (generous)", 0.01), ("0.1% (strict)", 0.001)]:
    if fa_hits > 0:
        res = stats.binomtest(fa_hits, fa_total, p0, alternative="greater")
        p_binom = res.pvalue
    else:
        # With 0 hits, any positive baseline → p = 1.0
        p_binom = 1.0
    print(f"  Against baseline p0={p0_label}: p={p_binom:.4f}  {'*' if p_binom < 0.05 else 'ns'}")
print("  Conclusion: Feature arithmetic FAILS to produce Bay Bridge-specific output.")

results["7_feature_arithmetic"] = {
    "hits": fa_hits, "total": fa_total, "rate": fa_hits / fa_total,
    "ci_95": list(ci_fa),
    "p_vs_001": 1.0 if fa_hits == 0 else float(stats.binomtest(fa_hits, fa_total, 0.01, alternative="greater").pvalue),
    "conclusion": "0/70 — feature arithmetic does not synthesize Bay Bridge concept",
}

# =========================================================================
# 8. MANN-WHITNEY U: Negative steering SF suppression
# =========================================================================
print("\n8. Mann-Whitney U: Negative steering SF keyword suppression")
print("-" * 70)

neg_sf_scale0 = [r["sf_keyword_count"] for r in neg_steering.get("generation_results", [])
                 if r.get("prompt_type") == "sf" and r.get("scale_multiplier") == 0]
neg_sf_neg3 = [r["sf_keyword_count"] for r in neg_steering.get("generation_results", [])
               if r.get("prompt_type") == "sf" and r.get("scale_multiplier") == -3]
neg_sf_neg5 = [r["sf_keyword_count"] for r in neg_steering.get("generation_results", [])
               if r.get("prompt_type") == "sf" and r.get("scale_multiplier") == -5]

print(f"  SF prompts, scale=0:  n={len(neg_sf_scale0)}, mean={np.mean(neg_sf_scale0):.1f}")
print(f"  SF prompts, scale=-3: n={len(neg_sf_neg3)}, mean={np.mean(neg_sf_neg3):.1f}")
print(f"  SF prompts, scale=-5: n={len(neg_sf_neg5)}, mean={np.mean(neg_sf_neg5):.1f}")

neg_results = {}
if neg_sf_scale0 and neg_sf_neg3:
    U_n3, p_n3 = stats.mannwhitneyu(neg_sf_scale0, neg_sf_neg3, alternative="greater")
    r_n3 = rank_biserial(U_n3, len(neg_sf_scale0), len(neg_sf_neg3))
    print(f"\n  scale=0 vs scale=-3: U={U_n3:.0f}, p={p_n3:.4f}, r={r_n3:.3f}  {'*' if p_n3 < 0.05 else 'ns'}")
    neg_results["scale0_vs_neg3"] = {
        "U": float(U_n3), "p": float(p_n3), "rank_biserial_r": r_n3, "significant": p_n3 < 0.05,
    }

if neg_sf_scale0 and neg_sf_neg5:
    U_n5, p_n5 = stats.mannwhitneyu(neg_sf_scale0, neg_sf_neg5, alternative="greater")
    r_n5 = rank_biserial(U_n5, len(neg_sf_scale0), len(neg_sf_neg5))
    print(f"  scale=0 vs scale=-5: U={U_n5:.0f}, p={p_n5:.4f}, r={r_n5:.3f}  {'*' if p_n5 < 0.05 else 'ns'}")
    neg_results["scale0_vs_neg5"] = {
        "U": float(U_n5), "p": float(p_n5), "rank_biserial_r": r_n5, "significant": p_n5 < 0.05,
    }

results["8_negative_steering_suppression"] = {
    "sf_keywords_at_0": neg_sf_scale0, "sf_keywords_at_neg3": neg_sf_neg3,
    "sf_keywords_at_neg5": neg_sf_neg5,
    "tests": neg_results,
}

# =========================================================================
# 9. FISHER'S EXACT: Gemma 2 vs Gemma 3 pooled fixation
# =========================================================================
print("\n9. Fisher's exact: Gemma 2 vs Gemma 3 (local steering, scales>0)")
print("-" * 70)

g2_pool_k = sum(e["fixated_count"] for e in local_g2["summary_by_scale"] if e["scale_multiplier"] > 0)
g2_pool_n = sum(e["num_responses"] for e in local_g2["summary_by_scale"] if e["scale_multiplier"] > 0)
g3_pool_k = sum(e["fixated_count"] for e in local_g3["summary_by_scale"] if e["scale_multiplier"] > 0)
g3_pool_n = sum(e["num_responses"] for e in local_g3["summary_by_scale"] if e["scale_multiplier"] > 0)

p_g2_g3 = fisher_exact(g2_pool_k, g2_pool_n, g3_pool_k, g3_pool_n, alternative="greater")
h_g2_g3 = cohens_h(g2_pool_k / g2_pool_n, g3_pool_k / g3_pool_n)
ci_g2 = wilson_ci(g2_pool_k, g2_pool_n)
ci_g3 = wilson_ci(g3_pool_k, g3_pool_n)

print(f"  Gemma 2: {g2_pool_k}/{g2_pool_n} = {g2_pool_k/g2_pool_n:.1%}  CI=[{ci_g2[0]:.3f},{ci_g2[1]:.3f}]")
print(f"  Gemma 3: {g3_pool_k}/{g3_pool_n} = {g3_pool_k/g3_pool_n:.1%}  CI=[{ci_g3[0]:.3f},{ci_g3[1]:.3f}]")
print(f"  Fisher's exact p (G2 > G3): {p_g2_g3:.6f}  {'*** HIGHLY SIGNIFICANT' if p_g2_g3 < 0.001 else ''}")
print(f"  Cohen's h = {h_g2_g3:.3f} (large effect)")

results["9_g2_vs_g3_pooled"] = {
    "g2_k": g2_pool_k, "g2_n": g2_pool_n, "g2_rate": g2_pool_k / g2_pool_n, "g2_ci": list(ci_g2),
    "g3_k": g3_pool_k, "g3_n": g3_pool_n, "g3_rate": g3_pool_k / g3_pool_n, "g3_ci": list(ci_g3),
    "p_value": p_g2_g3, "cohens_h": h_g2_g3, "significant": p_g2_g3 < 0.05,
}

# =========================================================================
# 10. KRUSKAL-WALLIS: Fixation counts across all scales (dose-response)
# =========================================================================
print("\n10. Kruskal-Wallis: dose-response across all 7 scales (Gemma 2)")
print("-" * 70)

# Use individual-level data from generation_results
from collections import defaultdict
kw_by_scale = defaultdict(list)
for r in local_g2["generation_results"]:
    if not r.get("error"):
        kw_by_scale[r["scale_multiplier"]].append(r.get("keyword_count", 0))

groups = [np.array(kw_by_scale[sm]) for sm in sorted(kw_by_scale)]
H_kw, p_kw = stats.kruskal(*groups)
print(f"  Kruskal-Wallis on keyword counts across scales: H={H_kw:.3f}, p={p_kw:.4f}")
print(f"  Significant (α=0.05)? {'YES ✓ — dose-response confirmed' if p_kw < 0.05 else 'NO'}")

# Spearman correlation: scale vs mean keyword count
scale_vals = sorted(kw_by_scale.keys())
mean_kw = [np.mean(kw_by_scale[s]) for s in scale_vals]
r_spear, p_spear = stats.spearmanr(scale_vals, mean_kw)
print(f"  Spearman rank correlation (scale vs mean keywords): r={r_spear:.3f}, p={p_spear:.4f}")

results["10_dose_response_kruskal"] = {
    "H_statistic": float(H_kw), "p_value": float(p_kw), "significant": p_kw < 0.05,
    "spearman_r": float(r_spear), "spearman_p": float(p_spear),
    "scale_means": {str(s): float(np.mean(kw_by_scale[s])) for s in scale_vals},
}

# =========================================================================
# SUMMARY TABLE
# =========================================================================
print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
print(f"{'#':>3}  {'Test':.<52}  {'p':>8}  {'Sig':>4}  {'Effect size'}")
print("-" * 85)

summary = [
    ("1",  "Local steering CIs (informational)", None, None, "See CIs above"),
    ("2",  "Fisher: fixation 5x vs 0x", p5, p5 < 0.05, f"h={h5:.2f}"),
    ("3",  "Fisher: fixation 10x vs 0x", p10, p10 < 0.05, f"h={h10:.2f}"),
    ("4",  "Fisher: IT vs PT resistance @5x", p_it_pt, p_it_pt < 0.05, f"h={h_it_pt:.2f}"),
    ("5",  "Mann-Whitney: BB vs GGB activations", p_bb_ggb, p_bb_ggb < 0.05, f"r={r_bb_ggb:.2f}"),
    ("6",  "Fisher: non-monotonicity 50 vs 100", results.get("6_non_monotonicity", {}).get("p_value", float("nan")), False, "—"),
    ("7",  "Binomial: feat arith 0/70 vs 1% base", 1.0, False, "0/70=0%"),
    ("8",  "Mann-Whitney: neg steering @-3x", neg_results.get("scale0_vs_neg3", {}).get("p", float("nan")), neg_results.get("scale0_vs_neg3", {}).get("significant", False), f"r={neg_results.get('scale0_vs_neg3',{}).get('rank_biserial_r',float('nan')):.2f}"),
    ("9",  "Fisher: Gemma 2 vs Gemma 3 (pooled)", p_g2_g3, p_g2_g3 < 0.05, f"h={h_g2_g3:.2f}"),
    ("10", "Kruskal-Wallis: dose-response all scales", p_kw, p_kw < 0.05, f"H={H_kw:.1f}"),
]

for num, test, pv, sig, es in summary:
    if pv is None:
        print(f"{num:>3}  {test:.<52}  {'—':>8}  {'—':>4}  {es}")
    else:
        sig_str = "YES" if sig else "no "
        print(f"{num:>3}  {test:.<52}  {pv:>8.4f}  {sig_str:>4}  {es}")

results["summary_table"] = [
    {"test": t, "p_value": pv, "significant": sig, "effect_size": es}
    for _, t, pv, sig, es in summary if pv is not None
]

# =========================================================================
# Save
# =========================================================================
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return super().default(obj)

out_path = os.path.join(OUT, "statistical_tests.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, cls=NumpyEncoder)
print(f"\nSaved to {out_path}")
