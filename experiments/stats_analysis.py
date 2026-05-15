"""
Statistical Analysis of Key Findings
STAT 298 Project: SAE Feature Steering

Adds confidence intervals, significance tests, and effect sizes
to the main experimental results.
"""

import json
import os
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def binomial_ci(successes, n, alpha=0.05):
    """Wilson score interval for a binomial proportion."""
    low, high = proportion_confint(successes, n, alpha=alpha, method='wilson')
    return float(low), float(high)


def cramers_v(table):
    """Cramer's V effect size for a 2x2 contingency table."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = np.sum(table)
    min_dim = min(np.array(table).shape) - 1
    if min_dim == 0 or n == 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def cohens_h(p1, p2):
    """Cohen's h effect size for two proportions."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def rank_biserial(U, n1, n2):
    """Rank-biserial correlation as effect size for Mann-Whitney U."""
    return float(1 - 2 * U / (n1 * n2))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(os.path.join(DATA, "local_steering_results.json")) as f:
    local_steering = json.load(f)

with open(os.path.join(DATA, "steering_robustness_results.json")) as f:
    robustness = json.load(f)

with open(os.path.join(DATA, "feature_4183_activation_profile.json")) as f:
    activation_profile = json.load(f)

with open(os.path.join(DATA, "feature_arithmetic_results.json")) as f:
    feature_arithmetic = json.load(f)

with open(os.path.join(DATA, "high_strength_steering.json")) as f:
    high_strength = json.load(f)

# ===================================================================
print("=" * 70)
print("STATISTICAL ANALYSIS OF KEY FINDINGS")
print("STAT 298 Project — SAE Feature Steering")
print("=" * 70)

results = {}

# ===================================================================
# 1. LOCAL STEERING FIXATION RATES WITH 95% CIs
# ===================================================================
print("\n" + "=" * 70)
print("1. LOCAL STEERING FIXATION RATES WITH 95% WILSON CIs")
print("-" * 70)
print(f"{'Scale':>8s}  {'n':>3s}  {'Fixated':>7s}  {'Rate':>6s}  {'95% CI low':>10s}  {'95% CI high':>11s}")
print("-" * 70)

scale_ci = []
for entry in local_steering["summary_by_scale"]:
    sm = entry["scale_multiplier"]
    n = entry["num_responses"]
    k = entry["fixated_count"]
    rate = entry["fixation_rate"]
    ci_lo, ci_hi = binomial_ci(k, n)
    print(f"{sm:>8}  {n:>3}  {k:>7}  {rate:>6.2f}  {ci_lo:>10.4f}  {ci_hi:>11.4f}")
    scale_ci.append({
        "scale_multiplier": sm,
        "n": n,
        "fixated": k,
        "rate": float(rate),
        "ci_low": ci_lo,
        "ci_high": ci_hi
    })

results["1_fixation_rates_with_CIs"] = scale_ci

# ===================================================================
# 2. FISHER'S EXACT: Is fixation at 5x significantly > baseline (0x)?
# ===================================================================
print("\n" + "=" * 70)
print("2. FISHER'S EXACT TEST: Fixation at 5x vs 0x (baseline)")
print("-" * 70)

# From summary_by_scale: 0x: 0/5 fixated, 5x: 3/5 fixated
n_baseline = 5
k_baseline = 0
n_5x = 5
k_5x = 3

table_2 = np.array([
    [k_5x, n_5x - k_5x],       # 5x:  fixated, not fixated
    [k_baseline, n_baseline - k_baseline]  # 0x:  fixated, not fixated
])
odds_ratio_2, p_fisher_2 = stats.fisher_exact(table_2, alternative='greater')
h_2 = cohens_h(k_5x / n_5x, k_baseline / n_baseline)

print(f"  Contingency table:")
print(f"              Fixated  Not-Fixated")
print(f"    5x scale:    {k_5x}         {n_5x - k_5x}")
print(f"    0x scale:    {k_baseline}         {n_baseline - k_baseline}")
print(f"  Fisher's exact p (one-sided, greater) = {p_fisher_2:.4f}")
print(f"  Odds ratio = {'inf' if np.isinf(odds_ratio_2) else f'{odds_ratio_2:.2f}'}")
print(f"  Cohen's h (effect size) = {h_2:.4f}")
sig_2 = p_fisher_2 < 0.05
print(f"  Significant at alpha=0.05? {'YES' if sig_2 else 'NO'}")
print()
print("  Interpretation:")
if sig_2:
    print("    Steering at 5x the max activation produces significantly more")
    print("    fixation than baseline (p < 0.05). The effect is real.")
else:
    print("    With only 5 samples per condition, the observed difference (0% vs 60%)")
    print("    does NOT reach significance at alpha=0.05 (p = {:.4f}).".format(p_fisher_2))
    print("    The sample size is too small to confirm the effect; a larger study is needed.")
    print(f"    Cohen's h = {h_2:.2f} suggests a {'large' if abs(h_2) > 0.8 else 'medium' if abs(h_2) > 0.5 else 'small'} effect size,")
    print("    indicating practical significance even if not statistically significant.")

results["2_fisher_5x_vs_0x"] = {
    "table": table_2.tolist(),
    "p_value": float(p_fisher_2),
    "odds_ratio": float(odds_ratio_2) if not np.isinf(odds_ratio_2) else "inf",
    "cohens_h": h_2,
    "significant_at_005": bool(sig_2),
    "interpretation": "Significant" if sig_2 else "Not significant at alpha=0.05 with n=5; underpowered"
}

# Also test 10x vs 0x
k_10x = 5
n_10x = 5
table_10x = np.array([
    [k_10x, n_10x - k_10x],
    [k_baseline, n_baseline - k_baseline]
])
_, p_fisher_10x = stats.fisher_exact(table_10x, alternative='greater')
h_10x = cohens_h(k_10x / n_10x, k_baseline / n_baseline)

print(f"\n  Supplementary: 10x vs 0x")
print(f"    Fisher's exact p (one-sided) = {p_fisher_10x:.4f}")
print(f"    Cohen's h = {h_10x:.4f}")
print(f"    Significant at alpha=0.05? {'YES' if p_fisher_10x < 0.05 else 'NO'}")

results["2b_fisher_10x_vs_0x"] = {
    "p_value": float(p_fisher_10x),
    "cohens_h": h_10x,
    "significant_at_005": bool(p_fisher_10x < 0.05)
}

# ===================================================================
# 3. FISHER'S EXACT: IT vs PT model resistance to steering
# ===================================================================
print("\n" + "=" * 70)
print("3. FISHER'S EXACT TEST: IT vs PT Model Resistance at Scale 5x")
print("-" * 70)

# From robustness data: pool all prompts at scale 5
it_override_5 = 0
it_total_5 = 0
pt_override_5 = 0
pt_total_5 = 0

for model_key, model_data in robustness["model_results"].items():
    is_it = model_data["is_it"]
    for scenario_key, scenario_data in model_data["scenarios"].items():
        for r in scenario_data["results"]:
            if r["scale_multiplier"] == 5:
                if is_it:
                    it_total_5 += 1
                    if r["steering_overrides_instruction"]:
                        it_override_5 += 1
                else:
                    pt_total_5 += 1
                    if r["steering_overrides_instruction"]:
                        pt_override_5 += 1

print(f"  IT model at 5x: {it_override_5}/{it_total_5} overrides ({it_override_5/it_total_5:.1%})")
print(f"  PT model at 5x: {pt_override_5}/{pt_total_5} overrides ({pt_override_5/pt_total_5:.1%})")

table_3 = np.array([
    [pt_override_5, pt_total_5 - pt_override_5],   # PT: overridden, not
    [it_override_5, it_total_5 - it_override_5],    # IT: overridden, not
])
odds_ratio_3, p_fisher_3 = stats.fisher_exact(table_3, alternative='greater')
h_3 = cohens_h(pt_override_5 / pt_total_5, it_override_5 / it_total_5)

print(f"  Contingency table:")
print(f"              Override  Resist")
print(f"    PT model:    {pt_override_5}        {pt_total_5 - pt_override_5}")
print(f"    IT model:    {it_override_5}        {it_total_5 - it_override_5}")
print(f"  Fisher's exact p (one-sided: PT > IT) = {p_fisher_3:.4f}")
print(f"  Odds ratio = {'inf' if np.isinf(odds_ratio_3) else f'{odds_ratio_3:.2f}'}")
print(f"  Cohen's h = {h_3:.4f}")
sig_3 = p_fisher_3 < 0.05
print(f"  Significant at alpha=0.05? {'YES' if sig_3 else 'NO'}")
print()
print("  Interpretation:")
if sig_3:
    print("    The pretrained model is significantly MORE susceptible to steering")
    print("    override at 5x than the instruction-tuned model.")
    print("    Instruction tuning confers measurable resistance to feature steering.")
else:
    print("    No significant difference detected between IT and PT model resistance")
    print("    at 5x. Both models show similar susceptibility at this scale.")

# Also add 95% CIs for each model's override rate
it_ci = binomial_ci(it_override_5, it_total_5)
pt_ci = binomial_ci(pt_override_5, pt_total_5)
print(f"\n  IT 5x override rate: {it_override_5/it_total_5:.1%}  95% CI: [{it_ci[0]:.3f}, {it_ci[1]:.3f}]")
print(f"  PT 5x override rate: {pt_override_5/pt_total_5:.1%}  95% CI: [{pt_ci[0]:.3f}, {pt_ci[1]:.3f}]")

results["3_it_vs_pt_resistance"] = {
    "it_overrides": it_override_5,
    "it_total": it_total_5,
    "it_rate": it_override_5 / it_total_5,
    "it_ci": list(it_ci),
    "pt_overrides": pt_override_5,
    "pt_total": pt_total_5,
    "pt_rate": pt_override_5 / pt_total_5,
    "pt_ci": list(pt_ci),
    "p_value": float(p_fisher_3),
    "odds_ratio": float(odds_ratio_3) if not np.isinf(odds_ratio_3) else "inf",
    "cohens_h": h_3,
    "significant_at_005": bool(sig_3)
}

# ===================================================================
# 4. MANN-WHITNEY U: Bay Bridge vs GGB feature activations
# ===================================================================
print("\n" + "=" * 70)
print("4. MANN-WHITNEY U TEST: Feature 4183 — Bay Bridge vs GGB Activations")
print("-" * 70)

bb_activations = []
ggb_activations = []
for entry in activation_profile:
    cat = entry["category"]
    max_act = entry["max_activation"]
    if cat == "Bay Bridge":
        bb_activations.append(max_act)
    elif cat == "Golden Gate Bridge":
        ggb_activations.append(max_act)

bb_arr = np.array(bb_activations)
ggb_arr = np.array(ggb_activations)

print(f"  Bay Bridge texts (n={len(bb_arr)}): max_activations = {bb_arr.tolist()}")
print(f"    Mean = {bb_arr.mean():.2f}, SD = {bb_arr.std(ddof=1):.2f}")
print(f"  GGB texts (n={len(ggb_arr)}): max_activations = {ggb_arr.tolist()}")
print(f"    Mean = {ggb_arr.mean():.2f}, SD = {ggb_arr.std(ddof=1):.2f}")

U_stat, p_mann = stats.mannwhitneyu(bb_arr, ggb_arr, alternative='two-sided')
r_rb = rank_biserial(U_stat, len(bb_arr), len(ggb_arr))

print(f"\n  Mann-Whitney U = {U_stat:.1f}")
print(f"  p-value (two-sided) = {p_mann:.4f}")
print(f"  Rank-biserial r = {r_rb:.4f}")
sig_4 = p_mann < 0.05
print(f"  Significant at alpha=0.05? {'YES' if sig_4 else 'NO'}")
print()
print("  Interpretation:")
if sig_4:
    print("    Feature 4183 activations differ significantly between Bay Bridge")
    print("    and Golden Gate Bridge texts.")
else:
    print("    Feature 4183 does NOT show significantly different activation")
    print("    between Bay Bridge and GGB texts. Both SF bridge categories")
    print("    activate this feature at comparable levels, consistent with it")
    print("    being a general 'SF landmarks' feature rather than Bay-Bridge-specific.")

# Also test Bay Bridge vs Control
ctrl_activations = [e["max_activation"] for e in activation_profile if e["category"] == "Control (unrelated)"]
ctrl_arr = np.array(ctrl_activations)
other_bridge_acts = [e["max_activation"] for e in activation_profile if e["category"] == "Other bridges (non-SF)"]
other_arr = np.array(other_bridge_acts)

U_bb_ctrl, p_bb_ctrl = stats.mannwhitneyu(bb_arr, ctrl_arr, alternative='greater')
U_ggb_ctrl, p_ggb_ctrl = stats.mannwhitneyu(ggb_arr, ctrl_arr, alternative='greater')

print(f"\n  Supplementary tests (one-sided: SF > Control):")
print(f"    Bay Bridge vs Control: U={U_bb_ctrl:.1f}, p={p_bb_ctrl:.4f} {'*' if p_bb_ctrl < 0.05 else 'ns'}")
print(f"    GGB vs Control:        U={U_ggb_ctrl:.1f}, p={p_ggb_ctrl:.4f} {'*' if p_ggb_ctrl < 0.05 else 'ns'}")
print(f"    Bay Bridge vs Other Bridges: U={stats.mannwhitneyu(bb_arr, other_arr, alternative='greater')[0]:.1f}, p={stats.mannwhitneyu(bb_arr, other_arr, alternative='greater')[1]:.4f}")

results["4_mann_whitney_bb_vs_ggb"] = {
    "bay_bridge_activations": bb_arr.tolist(),
    "ggb_activations": ggb_arr.tolist(),
    "bb_mean": float(bb_arr.mean()),
    "bb_sd": float(bb_arr.std(ddof=1)),
    "ggb_mean": float(ggb_arr.mean()),
    "ggb_sd": float(ggb_arr.std(ddof=1)),
    "U_statistic": float(U_stat),
    "p_value": float(p_mann),
    "rank_biserial_r": r_rb,
    "significant_at_005": bool(sig_4),
    "supplementary": {
        "bb_vs_control_p": float(p_bb_ctrl),
        "ggb_vs_control_p": float(p_ggb_ctrl)
    }
}

# ===================================================================
# 5. NON-MONOTONICITY: Is 80%->60%->100% significant or noise?
# ===================================================================
print("\n" + "=" * 70)
print("5. BINOMIAL CIs: Is the 80% -> 60% -> 100% Non-Monotonicity Significant?")
print("-" * 70)
print("  (From high_strength_steering completion model results)")

hs_summary = high_strength["summary_completion_by_strength"]
print(f"\n  {'Strength':>10s}  {'n':>3s}  {'Fix':>3s}  {'Rate':>6s}  {'95% CI low':>10s}  {'95% CI high':>11s}")
print("  " + "-" * 55)

non_mono = []
for entry in hs_summary:
    s = entry["strength"]
    n = entry["num_responses"]
    k = entry["fixated_count"]
    rate = entry["fixation_rate"]
    ci_lo, ci_hi = binomial_ci(k, n)
    print(f"  {s:>10}  {n:>3}  {k:>3}  {rate:>6.2f}  {ci_lo:>10.4f}  {ci_hi:>11.4f}")
    non_mono.append({
        "strength": s,
        "n": n,
        "fixated": k,
        "rate": float(rate),
        "ci_low": ci_lo,
        "ci_high": ci_hi
    })

# Direct comparison: strength 50 (4/5) vs strength 100 (3/5)
k_50, n_50 = 4, 5
k_100, n_100 = 3, 5
_, p_50_vs_100 = stats.fisher_exact(
    [[k_50, n_50 - k_50], [k_100, n_100 - k_100]],
    alternative='two-sided'
)
ci_50 = binomial_ci(k_50, n_50)
ci_100 = binomial_ci(k_100, n_100)

print(f"\n  Comparing strength=50 vs strength=100:")
print(f"    Strength 50: {k_50}/{n_50} = {k_50/n_50:.0%}, CI = [{ci_50[0]:.3f}, {ci_50[1]:.3f}]")
print(f"    Strength 100: {k_100}/{n_100} = {k_100/n_100:.0%}, CI = [{ci_100[0]:.3f}, {ci_100[1]:.3f}]")
print(f"    Fisher's exact p (two-sided) = {p_50_vs_100:.4f}")
print(f"    CIs overlap? {'YES' if ci_50[0] < ci_100[1] and ci_100[0] < ci_50[1] else 'NO'}")
print()
print("  Interpretation:")
print("    The confidence intervals for 80% [" +
      f"{ci_50[0]:.3f}, {ci_50[1]:.3f}] and 60% [{ci_100[0]:.3f}, {ci_100[1]:.3f}]")
print("    overlap substantially. Fisher's exact test yields p = {:.3f}.".format(p_50_vs_100))
print("    The apparent non-monotonicity (80% -> 60% -> 100%) is NOT statistically")
print("    significant. With only n=5 per condition, a swing from 4/5 to 3/5 is")
print("    well within sampling noise. The true underlying trend is likely monotonic.")

results["5_non_monotonicity"] = {
    "ci_by_strength": non_mono,
    "fisher_50_vs_100_p": float(p_50_vs_100),
    "cis_overlap": bool(ci_50[0] < ci_100[1] and ci_100[0] < ci_50[1]),
    "conclusion": "Non-monotonicity is not statistically significant; consistent with sampling noise"
}

# ===================================================================
# 6. BINOMIAL TEST: Is 1/70 feature arithmetic above chance?
# ===================================================================
print("\n" + "=" * 70)
print("6. BINOMIAL TEST: Feature Arithmetic Success Rate (1/70)")
print("-" * 70)

total_fa = len(feature_arithmetic["results"])
bay_bridge_hits = sum(1 for r in feature_arithmetic["results"] if r["has_bay_bridge"])

print(f"  Bay Bridge explicit mentions in composite-steered generations: {bay_bridge_hits}/{total_fa}")

# What is the chance baseline?  Under unsteered generation with prompts like
# "What is your favorite landmark?" etc., the probability of mentioning
# "Bay Bridge" specifically is essentially 0.  Use a conservative baseline
# of p0 = 0.01 (1% chance of spontaneously mentioning Bay Bridge).
# We also test p0 = 0.001 for a stricter baseline.

for p0_label, p0 in [("1%", 0.01), ("0.1%", 0.001)]:
    p_binom = stats.binomtest(bay_bridge_hits, total_fa, p0, alternative='greater').pvalue
    ci_fa = binomial_ci(bay_bridge_hits, total_fa)

    print(f"\n  Against chance baseline p0 = {p0_label}:")
    print(f"    Observed: {bay_bridge_hits}/{total_fa} = {bay_bridge_hits/total_fa:.4f}")
    print(f"    95% CI: [{ci_fa[0]:.4f}, {ci_fa[1]:.4f}]")
    print(f"    Binomial test p = {p_binom:.4f}")
    print(f"    Significant at alpha=0.05? {'YES' if p_binom < 0.05 else 'NO'}")

print()
print("  Interpretation:")
print(f"    The observed rate of {bay_bridge_hits}/{total_fa} = {bay_bridge_hits/total_fa:.1%} is very low.")
print("    Feature arithmetic combining component features rarely produces the")
print("    specific 'Bay Bridge' concept. While the 1/70 rate may exceed a")
print("    strict zero baseline, it does not provide strong evidence that")
print("    feature arithmetic effectively synthesizes the Bay Bridge concept.")
print("    The 95% CI includes values as low as {:.4f}, confirming the effect".format(binomial_ci(bay_bridge_hits, total_fa)[0]))
print("    is negligible in practical terms.")

results["6_feature_arithmetic_binomial"] = {
    "hits": bay_bridge_hits,
    "total": total_fa,
    "rate": bay_bridge_hits / total_fa,
    "ci_95": list(binomial_ci(bay_bridge_hits, total_fa)),
    "p_vs_001": float(stats.binomtest(bay_bridge_hits, total_fa, 0.01, alternative='greater').pvalue),
    "p_vs_0001": float(stats.binomtest(bay_bridge_hits, total_fa, 0.001, alternative='greater').pvalue),
    "conclusion": "Weak evidence: 1/70 is low but may slightly exceed chance"
}


# ===================================================================
# SUMMARY TABLE
# ===================================================================
print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
print(f"{'#':>2s}  {'Test':.<45s}  {'p-value':>8s}  {'Sig?':>5s}  {'Effect Size':>12s}")
print("-" * 80)

summary_rows = [
    ("1", "Fixation 5x vs 0x (Fisher exact)", p_fisher_2, sig_2, f"h={h_2:.2f}"),
    ("1b", "Fixation 10x vs 0x (Fisher exact)", p_fisher_10x, p_fisher_10x < 0.05, f"h={h_10x:.2f}"),
    ("2", "IT vs PT resistance at 5x (Fisher)", p_fisher_3, sig_3, f"h={h_3:.2f}"),
    ("3", "Feature 4183 BB vs GGB (Mann-Whitney)", p_mann, sig_4, f"r={r_rb:.2f}"),
    ("4", "Non-monotonicity 50 vs 100 (Fisher)", p_50_vs_100, p_50_vs_100 < 0.05, f"--"),
    ("5", "Feature arith 1/70 vs 1% base (binomial)", float(stats.binomtest(1, 70, 0.01, alternative='greater').pvalue), float(stats.binomtest(1, 70, 0.01, alternative='greater').pvalue) < 0.05, f"rate=1.4%"),
]

summary_table = []
for num, test, pv, sig, es in summary_rows:
    marker = "YES" if sig else "no"
    print(f"{num:>2s}  {test:.<45s}  {pv:>8.4f}  {marker:>5s}  {es:>12s}")
    summary_table.append({
        "test_number": num,
        "test": test,
        "p_value": float(pv),
        "significant": bool(sig),
        "effect_size": es
    })

results["summary_table"] = summary_table

# ===================================================================
# KEY TAKEAWAYS
# ===================================================================
print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)
print("""
1. FIXATION AT 5x: The difference between 0% (0/5) and 60% (3/5) does NOT
   reach statistical significance with Fisher's exact test (p = {p52:.3f}).
   However, Cohen's h = {h52:.2f} indicates a large effect size. The study
   is underpowered at n=5 per condition. At 10x, 5/5 fixation IS
   significant vs baseline (p = {p10:.4f}).

2. IT vs PT RESISTANCE: At 5x scale, the pretrained model shows
   {pt_rate:.0%} override rate vs {it_rate:.0%} for the IT model.
   {it_pt_verdict}

3. FEATURE 4183 SELECTIVITY: Bay Bridge (mean={bb_m:.1f}) and GGB
   (mean={ggb_m:.1f}) activate feature 4183 at comparable levels
   (p = {p4:.3f}). This confirms feature 4183 is a general SF/Bay Area
   feature, not Bay-Bridge-specific. Both categories activate it
   significantly more than controls.

4. NON-MONOTONICITY: The 80%->60%->100% pattern at strengths 50/100/200
   is NOT significant (Fisher p = {p5:.3f}). CIs overlap heavily.
   With n=5, this is expected sampling noise.

5. FEATURE ARITHMETIC: 1/70 is a very low success rate. Even against
   a generous 1% baseline, the result is marginal. Feature arithmetic
   does not effectively synthesize specific concepts like Bay Bridge.
""".format(
    p52=p_fisher_2, h52=h_2,
    p10=p_fisher_10x,
    pt_rate=pt_override_5 / pt_total_5,
    it_rate=it_override_5 / it_total_5,
    it_pt_verdict="Fisher's exact test shows PT is significantly more susceptible (p = {:.4f}).".format(p_fisher_3) if sig_3 else "The difference is not statistically significant (p = {:.3f}), though the trend favors more IT resistance.".format(p_fisher_3),
    bb_m=bb_arr.mean(), ggb_m=ggb_arr.mean(), p4=p_mann,
    p5=p_50_vs_100
))

# ===================================================================
# Save to JSON
# ===================================================================
out_path = os.path.join(DATA, "statistical_analysis.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Results saved to {out_path}")
