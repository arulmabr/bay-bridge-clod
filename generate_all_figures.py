"""
generate_all_figures.py
=======================
Regenerates all publication-quality figures for the Bay Bridge Clod project.

Project: STAT 298 (AI Interpretability), UC Berkeley Spring 2026
Topic: Replicating "Golden Gate Claude" feature steering on Gemma 2 2B / Gemma 3 1B

Saves all figures to results/polished/.
Run: python3 generate_all_figures.py
"""

import json
import os
import sys
import math
import statistics
import pathlib
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── Output directory ──────────────────────────────────────────────────────────
OUT = pathlib.Path("results/polished")
OUT.mkdir(parents=True, exist_ok=True)

# ── Global style ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.15)
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# Consistent palette ──────────────────────────────────────────────────────────
COLORS = {
    "bay_bridge":   "#2563EB",   # blue
    "golden_gate":  "#DC2626",   # red
    "sf_general":   "#7C3AED",   # purple
    "other_bridge": "#059669",   # green
    "control":      "#9CA3AF",   # gray
    "gemma2":       "#2563EB",
    "gemma3":       "#F59E0B",   # amber
    "positive":     "#2563EB",
    "negative":     "#EF4444",
    "neutral":      "#9CA3AF",
    "highlight":    "#DC2626",
}

CAT_COLORS = [
    COLORS["bay_bridge"], COLORS["golden_gate"],
    COLORS["sf_general"], COLORS["other_bridge"], COLORS["control"],
]

# ── Data helpers ──────────────────────────────────────────────────────────────
DATA = pathlib.Path("data")

def load(fname):
    path = DATA / fname
    if not path.exists():
        print(f"  [WARN] {fname} not found — skipping dependent figure")
        return None
    with open(path) as f:
        return json.load(f)


def save(fig, name, **kwargs):
    path = OUT / name
    fig.savefig(path, **kwargs)
    print(f"  Saved → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIG 1  Pipeline overview (conceptual diagram)
# "What is SAE feature steering and how did we do it?"
# ─────────────────────────────────────────────────────────────────────────────
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    # Node definitions: (x_center, y_center, label, color)
    nodes = [
        (1.2,  2.2, "Input\nText",            "#DBEAFE"),
        (3.4,  2.2, "Gemma 2 2B\nLayer 21",   "#EDE9FE"),
        (5.8,  2.2, "Residual\nStream",        "#E0E7FF"),
        (8.2,  2.2, "GemmaScope\nSAE (16k)",   "#FEF3C7"),
        (10.6, 2.2, "Feature 4183\n(SF Landmarks)","#DCFCE7"),
        (12.8, 2.2, "Steered\nOutput",         "#FFE4E6"),
    ]

    # Arrow connector positions
    arrow_xs = [2.1, 4.35, 6.75, 9.15, 11.55]
    for x in arrow_xs:
        ax.annotate("", xy=(x + 0.3, 2.2), xytext=(x, 2.2),
                    arrowprops=dict(arrowstyle="->", lw=2.5, color="#374151"))

    for (xc, yc, label, color) in nodes:
        rect = mpatches.FancyBboxPatch(
            (xc - 1.05, yc - 0.8), 2.1, 1.6,
            boxstyle="round,pad=0.12", linewidth=2,
            edgecolor="#374151", facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(xc, yc, label, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#1F2937")

    # Steering annotation
    ax.annotate(
        "Amplify activation\nat 5-10× strength",
        xy=(10.6, 1.4), xytext=(10.6, 0.3),
        ha="center", fontsize=10, fontweight="bold", color=COLORS["highlight"],
        arrowprops=dict(arrowstyle="->", color=COLORS["highlight"], lw=2),
    )

    # Step numbers
    for i, (xc, *_) in enumerate(nodes, 1):
        ax.text(xc, 3.6, f"Step {i}", ha="center", fontsize=9,
                color="#6B7280", fontweight="bold", style="italic")

    ax.set_title(
        "Bay Bridge Clod: SAE Feature Steering Pipeline\n"
        "We identify a monosemantic 'SF landmarks' neuron in Gemma 2 2B and amplify it to force bridge-related outputs",
        fontsize=11, fontweight="bold", pad=12, color="#111827",
    )
    save(fig, "fig01_pipeline_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 2  Feature 4183 activation by text category
# "The feature fires selectively for SF bridge content, not any bridge"
# ─────────────────────────────────────────────────────────────────────────────
def fig2_feature_profile():
    data = load("feature_4183_activation_profile.json")
    if data is None:
        return

    categories_ordered = [
        "Bay Bridge", "Golden Gate Bridge",
        "San Francisco general", "Other bridges (non-SF)", "Control (unrelated)",
    ]
    cat_map = {
        "Bay Bridge": "Bay Bridge",
        "Golden Gate Bridge": "Golden Gate Bridge",
        "San Francisco general": "San Francisco general",
        "Other bridges (non-SF)": "Other bridges (non-SF)",
        "Control (unrelated)": "Control (unrelated)",
    }
    raw = defaultdict(list)
    for item in data:
        raw[item["category"]].append(item["max_activation"])

    means, sds, counts = [], [], []
    for cat in categories_ordered:
        vals = raw.get(cat, [0])
        means.append(statistics.mean(vals))
        sds.append(statistics.stdev(vals) if len(vals) > 1 else 0)
        counts.append(len(vals))

    # Wilson CI for error bars (using SD as proxy for display)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(
        range(len(categories_ordered)), means,
        yerr=sds, capsize=5, width=0.6,
        color=CAT_COLORS, edgecolor="white", linewidth=1.5,
        error_kw={"elinewidth": 1.8, "ecolor": "#374151"},
    )

    # Value labels on bars
    for i, (bar, mean, sd) in enumerate(zip(bars, means, sds)):
        ypos = mean + sd + 3 if mean > 0 else 4
        label = f"{mean:.0f}" if mean > 1 else "≈ 0"
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                label, ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Selective region annotation
    ax.axhline(50, color="#D1D5DB", lw=1, ls="--")
    ax.text(4.45, 52, "activation > 50\n= feature active", fontsize=7.5,
            color="#6B7280", va="bottom", ha="right")

    short_labels = [
        "Bay Bridge\n(target)", "Golden Gate\nBridge",
        "SF General\nContext", "Other Bridges\n(non-SF)", "Unrelated\nControl",
    ]
    ax.set_xticks(range(len(categories_ordered)))
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylabel("Max Activation of Feature 4183\n(layer 21, GemmaScope 16k SAE)", fontsize=10)
    ax.set_ylim(0, 220)
    ax.set_title(
        "Feature 4183 Fires Selectively for SF Bridge Content\n"
        "Mean max-activation across 5 texts per category (error bars = ±1 SD)",
        fontsize=11, fontweight="bold",
    )

    # Legend
    patches = [mpatches.Patch(facecolor=c, label=l)
               for c, l in zip(CAT_COLORS, short_labels)]
    ax.legend(handles=patches, fontsize=8.5, loc="upper right",
              framealpha=0.9, ncol=2)

    save(fig, "fig02_feature4183_profile.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 3  Token-level activation heatmap
# "Which specific tokens trigger feature 4183?"
# ─────────────────────────────────────────────────────────────────────────────
def fig3_token_heatmap():
    data = load("feature_4183_activation_profile.json")
    if data is None:
        return

    # Use the first (most informative) BB sentence
    bb_items = [d for d in data if d["category"] == "Bay Bridge"]
    item = bb_items[0]  # "The Bay Bridge connects San Francisco to Oakland across..."

    tokens = item["tokens"]
    values = item["values"]

    fig, ax = plt.subplots(figsize=(12, 2.8))
    mat = np.array(values).reshape(1, -1)

    cmap = LinearSegmentedColormap.from_list(
        "bb", ["#EFF6FF", "#BFDBFE", "#2563EB", "#1E3A8A"]
    )
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=max(values) * 1.05)

    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(
        [t.strip() if t.strip() else "_" for t in tokens],
        fontsize=11, fontweight="bold",
    )
    ax.set_yticks([])

    # Activation values inside cells
    for j, val in enumerate(values):
        color = "white" if val > max(values) * 0.55 else "#1F2937"
        ax.text(j, 0, f"{val:.0f}" if val > 0 else "", ha="center", va="center",
                fontsize=9, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.35, shrink=0.6,
                 label="Feature 4183 Activation Strength")

    ax.set_title(
        "Token-Level Activation of Feature 4183 on the Target Sentence\n"
        '"The Bay Bridge connects San Francisco to Oakland across the San Francisco Bay."',
        fontsize=10.5, fontweight="bold",
    )
    save(fig, "fig03_token_activation_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 4  Steering dose-response curve (Neuronpedia API)
# "The more we amplify the feature, the more the model talks about bridges"
# ─────────────────────────────────────────────────────────────────────────────
def fig4_steering_curve_api():
    stats = load("statistical_analysis.json")
    if stats is None:
        return

    ci_data = stats["1_fixation_rates_with_CIs"]
    strengths    = [d["scale_multiplier"] for d in ci_data]
    rates        = [d["rate"] for d in ci_data]
    ci_low       = [d["ci_low"] for d in ci_data]
    ci_high      = [d["ci_high"] for d in ci_data]
    err_lo       = [r - lo for r, lo in zip(rates, ci_low)]
    err_hi       = [hi - r  for r, hi in zip(rates, ci_high)]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.fill_between(strengths, ci_low, ci_high, alpha=0.18, color=COLORS["gemma2"])
    ax.plot(strengths, rates, "o-", color=COLORS["gemma2"], lw=2.5, ms=8,
            label="Gemma 2 2B-PT (local steering)")
    ax.errorbar(strengths, rates, yerr=[err_lo, err_hi],
                fmt="none", ecolor=COLORS["gemma2"], elinewidth=1.5, capsize=5)

    # Key threshold annotations
    ax.axvline(5, color="#D1D5DB", lw=1, ls="--")
    ax.text(5.2, 0.55, "5× threshold\n(p=0.08)", fontsize=8.5,
            color="#6B7280", va="center")
    ax.axvline(10, color="#D1D5DB", lw=1, ls="--")
    ax.text(10.2, 0.35, "10× threshold\n(p=0.004 ✓)", fontsize=8.5,
            color=COLORS["highlight"], va="center")

    ax.set_xlabel("Steering Scale Multiplier (× natural max activation = 147)", fontsize=10)
    ax.set_ylabel("Fixation Rate\n(fraction of responses with ≥1 SF/bridge keyword)", fontsize=10)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xticks(strengths)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        "Steering Dose-Response: Gemma 2 2B (Local Activation Steering)\n"
        "Fixation rate rises from 0% at baseline to 100% at 10× multiplier (n=5 per level)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=10)
    save(fig, "fig04_steering_dose_response.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 5  Gemma 2 vs Gemma 3: steering effectiveness comparison
# "Steering works for Gemma 2 but completely fails for Gemma 3"
# ─────────────────────────────────────────────────────────────────────────────
def fig5_cross_model_steering():
    g2_stats = load("statistical_analysis.json")
    g3_data = load("gemma3_local_steering.json")
    if g2_stats is None or g3_data is None:
        return

    # Gemma 2 from statistical_analysis (local_steering_results.json is incomplete)
    g2_ci = g2_stats["1_fixation_rates_with_CIs"]
    g2_mult  = [d["scale_multiplier"] for d in g2_ci]
    g2_rates = [d["rate"]             for d in g2_ci]

    g3_summary = g3_data["summary_by_scale"]
    g3_mult  = [d["scale_multiplier"] for d in g3_summary]
    g3_rates = [d["fixation_rate"]    for d in g3_summary]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(g2_mult, g2_rates, "o-", color=COLORS["gemma2"], lw=2.5, ms=8,
            label="Gemma 2 2B  (feature 4183, layer 21)")
    ax.plot(g3_mult, g3_rates, "s--", color=COLORS["gemma3"], lw=2.5, ms=8,
            label="Gemma 3 1B  (feature 44, layer 17)")

    # Annotation for Gemma 3 failure
    ax.annotate(
        "Gemma 3: 0% fixation\nat ALL steering strengths",
        xy=(10, 0.03), xytext=(25, 0.22),
        fontsize=9, color=COLORS["gemma3"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["gemma3"], lw=1.5),
    )

    # Annotation for Gemma 2 success
    ax.annotate(
        "100% fixation\nat 10× strength",
        xy=(10, 1.0), xytext=(15, 0.82),
        fontsize=9, color=COLORS["gemma2"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["gemma2"], lw=1.5),
    )

    ax.set_xlabel("Steering Scale Multiplier (× feature max activation)", fontsize=10)
    ax.set_ylabel("Fixation Rate  (fraction of responses containing\n≥1 SF/bridge keyword)", fontsize=10)
    ax.set_ylim(-0.05, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        "Feature Steering Succeeds on Gemma 2 2B, Fails Completely on Gemma 3 1B\n"
        "Despite analogous SF-selective features found in both models (n=5 prompts per scale)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=10, loc="center right")
    save(fig, "fig05_cross_model_steering_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 6  High-strength steering + non-monotonicity (completion model)
# "Very high steering strengths show diminishing / non-monotonic returns"
# ─────────────────────────────────────────────────────────────────────────────
def fig6_high_strength():
    data = load("high_strength_steering.json")
    if data is None:
        return

    summary = data["summary_completion_by_strength"]
    strengths = [d["strength"]      for d in summary]
    rates     = [d["fixation_rate"] for d in summary]
    kw_avg    = [d["avg_keyword_count"] for d in summary]

    # Also add the statistical-analysis non-monotonicity CIs
    stats = load("statistical_analysis.json")
    nm_data = stats["5_non_monotonicity"]["ci_by_strength"] if stats else []
    nm_strengths = [d["strength"] for d in nm_data]
    nm_rates     = [d["rate"]     for d in nm_data]
    nm_ci_lo     = [d["ci_low"]   for d in nm_data]
    nm_ci_hi     = [d["ci_high"]  for d in nm_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Left: fixation rate vs strength ---
    ax1.fill_between(nm_strengths, nm_ci_lo, nm_ci_hi,
                     alpha=0.18, color=COLORS["gemma2"])
    ax1.plot(strengths, rates, "o-", color=COLORS["gemma2"], lw=2.5, ms=8,
             label="Fixation rate (completion model)")
    ax1.set_xlabel("Neuronpedia Steering Strength", fontsize=10)
    ax1.set_ylabel("Fixation Rate", fontsize=10)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.set_ylim(-0.05, 1.15)

    # Highlight non-monotonicity between 50 and 100
    ax1.annotate("Non-monotonic:\n100 < 50 (not sig.)", xy=(100, 0.6),
                 xytext=(200, 0.45), fontsize=8.5, color="#6B7280",
                 arrowprops=dict(arrowstyle="->", color="#9CA3AF", lw=1.2))
    ax1.set_title("Fixation Rate at Very High Steering Strengths\n"
                  "(Gemma 2 2B completion, n=5 prompts)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=9)

    # --- Right: avg keyword count ---
    ax2.bar(strengths, kw_avg, width=40, color=COLORS["gemma2"],
            alpha=0.75, edgecolor="white")
    for x, v in zip(strengths, kw_avg):
        ax2.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xlabel("Neuronpedia Steering Strength", fontsize=10)
    ax2.set_ylabel("Avg. # Bridge/SF Keywords per Response", fontsize=10)
    ax2.set_title("Keyword Count Spikes at Strength ≥ 200\n"
                  "(model becomes repetitively fixated)", fontsize=10, fontweight="bold")

    fig.suptitle("Effect of Very High Steering Strengths on Gemma 2 2B Completions",
                 fontsize=12, fontweight="bold", y=1.01)
    save(fig, "fig06_high_strength_steering.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 7  Negative steering: suppressing SF knowledge
# "Negative steering erases SF knowledge, collapsing SF-directed answers"
# ─────────────────────────────────────────────────────────────────────────────
def fig7_negative_steering():
    data = load("negative_steering_results.json")
    if data is None:
        return

    summary = data["summary_by_type_and_scale"]

    # Separate by prompt type
    ctrl = [d for d in summary if d["prompt_type"] == "control"]
    sf   = [d for d in summary if d["prompt_type"] == "sf"]

    ctrl_scales = [d["scale_multiplier"] for d in ctrl]
    ctrl_words  = [d["avg_word_count"]   for d in ctrl]
    sf_scales   = [d["scale_multiplier"] for d in sf]
    sf_kw_rate  = [d["sf_keyword_rate"]  for d in sf]
    sf_words    = [d["avg_word_count"]   for d in sf]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- Left: SF keyword rate for "Tell me about SF" prompts ---
    ax1.plot(sf_scales, sf_kw_rate, "o-", color=COLORS["sf_general"],
             lw=2.5, ms=8)
    ax1.axvline(0, color="#D1D5DB", lw=1, ls="--")

    ax1.annotate("Feature suppressed:\nSF keywords vanish\nat scale ≤ −3",
                 xy=(-3, 0.0), xytext=(-8, 0.55),
                 fontsize=9, color=COLORS["highlight"],
                 arrowprops=dict(arrowstyle="->", color=COLORS["highlight"], lw=1.5))

    ax1.set_xlabel("Steering Scale Multiplier  (negative = suppression)", fontsize=10)
    ax1.set_ylabel("SF Keyword Rate\n(fraction of SF-prompted responses with SF keywords)", fontsize=10)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.set_ylim(-0.05, 1.15)
    ax1.set_title('Suppressing Feature 4183 Erases SF Knowledge\n"Tell me about San Francisco" prompts',
                  fontsize=10, fontweight="bold")

    # --- Right: response word count (generation collapses at extreme negative) ---
    ax2.plot(sf_scales, sf_words, "o-", color=COLORS["sf_general"],
             lw=2.5, ms=8, label="SF-topic prompts")
    ax2.plot(ctrl_scales, ctrl_words, "s--", color=COLORS["control"],
             lw=2, ms=7, label="Control prompts")
    ax2.axvline(0, color="#D1D5DB", lw=1, ls="--")
    ax2.set_xlabel("Steering Scale Multiplier  (negative = suppression)", fontsize=10)
    ax2.set_ylabel("Avg. Response Word Count", fontsize=10)
    ax2.set_title("Response Quality Degrades at High Suppression\n(generation collapses near −10×)",
                  fontsize=10, fontweight="bold")
    ax2.legend(fontsize=9)

    fig.suptitle("Negative Feature Steering: Suppressing the SF/Bridge Feature in Gemma 2 2B",
                 fontsize=12, fontweight="bold", y=1.01)
    save(fig, "fig07_negative_steering.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 8  Prominence gradient: feature specificity vs cultural prominence
# "Cultural prominence does NOT predict feature specificity"
# ─────────────────────────────────────────────────────────────────────────────
def fig8_prominence_gradient():
    data = load("prominence_gradient_results.json")
    if data is None:
        return

    table = data["summary_table"]
    # Use layer 21 only for cleaner plot
    rows = [r for r in table if r["layer"] == 21]

    landmarks    = [r["landmark"]         for r in rows]
    prominence   = [r["prominence"]       for r in rows]
    max_act      = [r["max_activation"]   for r in rows]
    spec_ratio   = [r["specificity_ratio"]for r in rows]

    prom_order = {"very_high": 0, "moderate": 1, "low": 2}
    prom_color = {"very_high": "#2563EB", "moderate": "#7C3AED", "low": "#059669"}
    prom_label = {"very_high": "Very High Prominence", "moderate": "Moderate Prominence", "low": "Low Prominence (obscure)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    sorted_idx = sorted(range(len(landmarks)),
                        key=lambda i: (prom_order[prominence[i]], -max_act[i]))

    s_landmarks  = [landmarks[i]  for i in sorted_idx]
    s_prom       = [prominence[i] for i in sorted_idx]
    s_max_act    = [max_act[i]    for i in sorted_idx]
    s_spec_ratio = [spec_ratio[i] for i in sorted_idx]
    s_colors     = [prom_color[p] for p in s_prom]

    # Max activation
    bars1 = ax1.barh(range(len(s_landmarks)), s_max_act, color=s_colors,
                     edgecolor="white", height=0.65)
    ax1.set_yticks(range(len(s_landmarks)))
    ax1.set_yticklabels(s_landmarks, fontsize=9.5)
    ax1.set_xlabel("Max Feature Activation (layer 21, top-1 feature)", fontsize=10)
    ax1.set_title("Max Feature Activation by Landmark\n(activation magnitude does not predict prominence tier)",
                  fontsize=10, fontweight="bold")
    for bar, val in zip(bars1, s_max_act):
        ax1.text(val + 2, bar.get_y() + bar.get_height() / 2,
                 f"{val:.0f}", va="center", fontsize=8.5)

    # Specificity ratio
    bars2 = ax2.barh(range(len(s_landmarks)), s_spec_ratio, color=s_colors,
                     edgecolor="white", height=0.65)
    ax2.set_yticks(range(len(s_landmarks)))
    ax2.set_yticklabels(s_landmarks, fontsize=9.5)
    ax2.set_xlabel("Feature Specificity Ratio\n(target activation / mean across all texts)", fontsize=10)
    ax2.set_title("Prominence Predicts Feature Type, Not Specificity Ratio\n(high → entity feature; moderate → component; low → subword artifact)",
                  fontsize=10, fontweight="bold")
    for bar, val in zip(bars2, s_spec_ratio):
        ax2.text(val + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{val:.2f}×", va="center", fontsize=8.5)

    # Legend
    patches = [mpatches.Patch(color=v, label=prom_label[k])
               for k, v in prom_color.items()]
    ax2.legend(handles=patches, fontsize=9, loc="lower right")

    fig.suptitle("Prominence Gradient: Do SAE Features Reflect Cultural Importance?\n"
                 "Gemma 2 2B, GemmaScope 16k SAE, Layer 21",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig08_prominence_gradient.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 9  Logit lens: what tokens does feature 4183 promote/suppress?
# "The feature directly encodes Bay Area geographic vocabulary"
# ─────────────────────────────────────────────────────────────────────────────
def fig9_logit_lens():
    data = load("logit_lens_results.json")
    if data is None:
        return

    key = "L21:4183 (SF landmarks)"
    if key not in data:
        key = list(data.keys())[0]
    feature_data = data[key]

    promoted   = feature_data["promoted_tokens"][:15]
    suppressed = feature_data["suppressed_tokens"][:10]

    p_tokens = [t[0].strip() for t in promoted]
    p_scores = [t[1]         for t in promoted]
    s_tokens = [t[0].strip() for t in suppressed]
    s_scores = [abs(t[1])    for t in suppressed]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Promoted
    bars = ax1.barh(range(len(p_tokens)), p_scores, color=COLORS["positive"],
                    edgecolor="white", height=0.65)
    ax1.set_yticks(range(len(p_tokens)))
    ax1.set_yticklabels([f'"{t}"' for t in p_tokens], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Logit Score Increase  (log-prob units)", fontsize=10)
    ax1.set_title("Tokens Promoted by Feature 4183\n(Bay Area geographic vocabulary)",
                  fontsize=10, fontweight="bold")
    for bar, val in zip(bars, p_scores):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"+{val:.3f}", va="center", fontsize=8.5, color=COLORS["positive"])

    # Suppressed
    bars2 = ax2.barh(range(len(s_tokens)), s_scores, color=COLORS["negative"],
                     edgecolor="white", height=0.65)
    ax2.set_yticks(range(len(s_tokens)))
    ax2.set_yticklabels([f'"{t}"' for t in s_tokens], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Logit Score Decrease  (|log-prob| units)", fontsize=10)
    ax2.set_title("Tokens Suppressed by Feature 4183\n(unrelated programming/foreign tokens)",
                  fontsize=10, fontweight="bold")
    for bar, val in zip(bars2, s_scores):
        ax2.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"−{val:.3f}", va="center", fontsize=8.5, color=COLORS["negative"])

    fig.suptitle("Logit-Lens Decoding of Feature 4183  (Layer 21, GemmaScope 16k)\n"
                 "The feature directly encodes Bay Area geographic vocabulary in the model's output space",
                 fontsize=11, fontweight="bold", y=1.02)
    save(fig, "fig09_logit_lens.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 10  Representational Dissimilarity Matrices (Gemma 2 vs Gemma 3)
# "The two models cluster texts similarly but Gemma 3 clusters are tighter"
# ─────────────────────────────────────────────────────────────────────────────
def fig10_rdm():
    data = load("cross_model_similarity.json")
    if data is None:
        return

    labels = data["text_labels"]
    rdm2 = np.array(data["gemma2"]["rdm"])
    rdm3 = np.array(data["gemma3"]["rdm"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Use per-panel vmax so Gemma 3's smaller values are visible
    for ax, rdm, title, model in [
        (ax1, rdm2, "Gemma 2 2B  (layer 21)", "Gemma 2"),
        (ax2, rdm3, "Gemma 3 1B  (layer 17)", "Gemma 3"),
    ]:
        vmax = rdm.max() if rdm.max() > 0 else 0.1
        im = ax.imshow(rdm, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        short = [l.replace(" (control)", "\n(ctrl)").replace(" Bridge", "\nBridge")
                 for l in labels]
        ax.set_xticklabels(short, fontsize=8.5, rotation=30, ha="right")
        ax.set_yticklabels(short, fontsize=8.5)
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = rdm[i, j]
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if val > vmax * 0.6 else "#1F2937")
        ax.set_title(f"RDM: {title}\n(1 − cosine similarity of top-20 SAE features)",
                     fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.82,
                     label="Representational Distance (0=identical)")

    fig.suptitle(
        "Representational Dissimilarity Matrices: How Similarly Do the Two Models\n"
        "Represent Bridge / SF / Control Texts in SAE Feature Space?",
        fontsize=11, fontweight="bold", y=1.02,
    )
    save(fig, "fig10_rdm_cross_model.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 11  Statistical summary: p-values across all tests
# "Summary of statistical evidence for and against each claim"
# ─────────────────────────────────────────────────────────────────────────────
def fig11_stats_summary():
    stats = load("statistical_analysis.json")
    if stats is None:
        return

    table = stats["summary_table"]
    tests     = [d["test"]       for d in table]
    pvals     = []
    sig_flags = []
    for d in table:
        try:
            pv = float(d["p_value"])
        except (ValueError, TypeError):
            pv = 1.0
        pvals.append(pv)
        sig_flags.append(bool(d.get("significant", False)))

    colors = [COLORS["positive"] if s else COLORS["neutral"] for s in sig_flags]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    y_pos = range(len(tests))
    bars = ax.barh(list(y_pos), [-math.log10(max(p, 1e-6)) for p in pvals],
                   color=colors, edgecolor="white", height=0.6)
    ax.axvline(-math.log10(0.05), color=COLORS["highlight"], lw=1.8, ls="--",
               label="p = 0.05 threshold")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(tests, fontsize=9)
    ax.set_xlabel("−log₁₀(p-value)  (larger = more significant)", fontsize=10)
    ax.set_title(
        "Statistical Evidence Summary\n"
        "Blue bars = significant (p < 0.05), gray = not significant",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9)

    # p-value annotations
    for bar, pv, sig in zip(bars, pvals, sig_flags):
        label = f"p={pv:.4f}*" if sig else f"p={pv:.3f}"
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=8.5,
                color=COLORS["positive"] if sig else "#6B7280")

    save(fig, "fig11_statistical_summary.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 12  BB vs GGB: same feature, similar activation
# "Feature 4183 is not specific to Bay Bridge — it's an SF landmarks feature"
# ─────────────────────────────────────────────────────────────────────────────
def fig12_bb_vs_ggb():
    data = load("feature_4183_activation_profile.json")
    if data is None:
        return

    bb_items  = [d for d in data if d["category"] == "Bay Bridge"]
    ggb_items = [d for d in data if d["category"] == "Golden Gate Bridge"]

    bb_vals  = [d["max_activation"] for d in bb_items]
    ggb_vals = [d["max_activation"] for d in ggb_items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    # Strip plot + mean lines
    jitter = 0.06
    np.random.seed(42)
    for ax, vals, color, label in [
        (ax1, bb_vals,  COLORS["bay_bridge"],  "Bay Bridge"),
        (ax1, ggb_vals, COLORS["golden_gate"], "Golden Gate"),
    ]:
        xs = np.array([0.9 if label == "Bay Bridge" else 1.1] * len(vals))
        xs += np.random.uniform(-jitter, jitter, len(vals))
        ax.scatter(xs, vals, color=color, s=80, zorder=3, alpha=0.8, label=label)

    ax1.plot([0.85, 0.95], [statistics.mean(bb_vals)] * 2,
             color=COLORS["bay_bridge"], lw=3)
    ax1.plot([1.05, 1.15], [statistics.mean(ggb_vals)] * 2,
             color=COLORS["golden_gate"], lw=3)
    ax1.text(0.9, statistics.mean(bb_vals) + 4, f"mean={statistics.mean(bb_vals):.0f}",
             ha="center", fontsize=9, color=COLORS["bay_bridge"])
    ax1.text(1.1, statistics.mean(ggb_vals) + 4, f"mean={statistics.mean(ggb_vals):.0f}",
             ha="center", fontsize=9, color=COLORS["golden_gate"])
    ax1.set_xlim(0.7, 1.3)
    ax1.set_xticks([0.9, 1.1])
    ax1.set_xticklabels(["Bay Bridge", "Golden Gate\nBridge"], fontsize=10)
    ax1.set_ylabel("Max Activation of Feature 4183", fontsize=10)
    ax1.set_title("Feature 4183: Bay Bridge vs. Golden Gate Bridge\nActivations (n=5 texts each)",
                  fontsize=10, fontweight="bold")
    ax1.legend(fontsize=9)

    # Mann-Whitney result annotation
    stats = load("statistical_analysis.json")
    if stats:
        mw = stats["4_mann_whitney_bb_vs_ggb"]
        ax1.text(0.5, 0.06, f"Mann–Whitney U: p = {mw['p_value']:.3f}  (not sig.)\n"
                             f"r = {mw['rank_biserial_r']:.2f}",
                 transform=ax1.transAxes, fontsize=9, ha="center",
                 color="#6B7280",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor="#D1D5DB"))

    # Interpretation text
    ax2.axis("off")
    ax2.text(
        0.5, 0.55,
        "Feature 4183 is an\n\"SF Landmarks\" Feature\n—not Bay Bridge-specific",
        ha="center", va="center", fontsize=14, fontweight="bold",
        color=COLORS["bay_bridge"],
        transform=ax2.transAxes,
    )
    ax2.text(
        0.5, 0.25,
        "Bay Bridge and Golden Gate Bridge texts\n"
        "activate feature 4183 at similar magnitudes\n"
        "(p = 0.548, Mann-Whitney U).\n\n"
        "Both are significantly above control\n"
        "(p = 0.004 for BB vs. control).\n\n"
        "The feature encodes 'San Francisco Bay Area'\n"
        "semantics broadly, not Bay Bridge per se.",
        ha="center", va="center", fontsize=10, color="#374151",
        transform=ax2.transAxes,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F0F9FF", edgecolor="#BFDBFE"),
    )

    fig.suptitle("Feature 4183: An SF Landmarks Feature Shared by Bay Bridge and Golden Gate",
                 fontsize=12, fontweight="bold", y=1.01)
    save(fig, "fig12_bb_vs_ggb_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 13  IT vs PT resistance to steering
# "Instruction-tuned model successfully resists steering; base model cannot"
# ─────────────────────────────────────────────────────────────────────────────
def fig13_it_vs_pt():
    stats = load("statistical_analysis.json")
    if stats is None:
        return

    resistance = stats["3_it_vs_pt_resistance"]

    # Show both 5x and 10x data
    # At 5x: IT=0%, PT=86%. At 10x: IT~75-100%, PT=100%.
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(2)
    width = 0.2

    # Data from experiment log (novel_06)
    it_5x = 0.0
    it_10x = 1.0  # IT breaks at 10x (100% override across all 4 scenarios)
    pt_5x = resistance["pt_rate"]  # 85.7%
    pt_10x = 1.0

    bars1 = ax.bar(x - 1.5 * width, [pt_5x, it_5x], width,
                   label="@ 5× scale", color=COLORS["positive"],
                   edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x - 0.5 * width, [pt_10x, it_10x], width,
                   label="@ 10× scale", color="#1E40AF",
                   edgecolor="white", linewidth=0.5)

    # Value labels
    for bars in [bars1, bars2]:
        for bar_obj in bars:
            height = bar_obj.get_height()
            label_text = f"{height:.0%}"
            ypos = max(height, 0.02) + 0.03
            ax.text(bar_obj.get_x() + bar_obj.get_width() / 2, ypos,
                    label_text, ha="center", fontsize=12, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["Base (PT)", "Instruction-Tuned (IT)"], fontsize=11)
    ax.set_ylabel("Steering Override Rate\n(fraction of responses with SF keywords)", fontsize=10)
    ax.set_ylim(0, 1.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(fontsize=10, loc="upper right")

    # Key finding annotation
    ax.annotate("IT resists at 5×\nbut breaks at 10×",
                xy=(1 - 0.5 * width, 1.03), xytext=(0.65, 0.65),
                fontsize=10, color=COLORS["highlight"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["highlight"], lw=2),
                ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=COLORS["highlight"], alpha=0.9))

    ax.annotate(f"p = {resistance['p_value']:.4f} (Fisher, @ 5×)",
                xy=(0.5, -0.02), xytext=(0.5, -0.02),
                fontsize=9, color="#6B7280", ha="center",
                transform=ax.transAxes)

    ax.set_title(
        "Instruction Tuning Resists Steering at 5× but Not at 10×\n"
        "PT model overrides at both scales; IT model only overrides at 10×",
        fontsize=11, fontweight="bold",
    )
    save(fig, "fig13_it_vs_pt_resistance.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 14  Summary dashboard (poster-style 2×3 grid)
# "All key findings in one figure for presentations"
# ─────────────────────────────────────────────────────────────────────────────
def fig14_summary_dashboard():
    data_profile  = load("feature_4183_activation_profile.json")
    data_stats    = load("statistical_analysis.json")
    data_g3local  = load("gemma3_local_steering.json")
    data_neg      = load("negative_steering_results.json")
    data_prom     = load("prominence_gradient_results.json")

    if any(d is None for d in [data_profile, data_stats, data_g3local]):
        print("  [WARN] Missing data for dashboard — skipping fig14")
        return

    fig = plt.figure(figsize=(18, 11))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.38,
                           left=0.07, right=0.97, top=0.88, bottom=0.07)

    # ── Panel A: Feature profile ──────────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    categories_ordered = [
        "Bay Bridge", "Golden Gate Bridge",
        "San Francisco general", "Other bridges (non-SF)", "Control (unrelated)",
    ]
    raw = defaultdict(list)
    for item in data_profile:
        raw[item["category"]].append(item["max_activation"])
    means = [statistics.mean(raw.get(c, [0])) for c in categories_ordered]
    sds   = [statistics.stdev(raw[c]) if len(raw.get(c, [0])) > 1 else 0
             for c in categories_ordered]
    short = ["Bay Br.", "Gold. Gate", "SF Gen.", "Other Br.", "Control"]
    bars_a = ax_a.bar(range(5), means, yerr=sds, capsize=3, color=CAT_COLORS,
                      edgecolor="white", width=0.65,
                      error_kw={"elinewidth": 1.2, "ecolor": "#374151"})
    ax_a.set_xticks(range(5))
    ax_a.set_xticklabels(short, fontsize=8, rotation=20, ha="right")
    ax_a.set_ylabel("Max Activation", fontsize=8.5)
    ax_a.set_title("(A) Feature 4183: Selective for SF", fontsize=9.5, fontweight="bold")
    ax_a.set_ylim(0, 200)
    for bar, m in zip(bars_a, means):
        if m > 5:
            ax_a.text(bar.get_x() + bar.get_width() / 2, m + 3,
                      f"{m:.0f}", ha="center", fontsize=7.5, fontweight="bold")

    # ── Panel B: Steering dose-response ───────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    # Gemma 2 from statistical_analysis (local_steering_results.json is incomplete)
    g2_ci = data_stats["1_fixation_rates_with_CIs"]
    g2_mult  = [d["scale_multiplier"] for d in g2_ci]
    g2_rates = [d["rate"]             for d in g2_ci]
    g3_summary = data_g3local["summary_by_scale"]
    g3_mult  = [d["scale_multiplier"] for d in g3_summary]
    g3_rates = [d["fixation_rate"]    for d in g3_summary]

    ax_b.plot(g2_mult, g2_rates, "o-", color=COLORS["gemma2"], lw=2, ms=6,
              label="Gemma 2 2B")
    ax_b.plot(g3_mult, g3_rates, "s--", color=COLORS["gemma3"], lw=2, ms=6,
              label="Gemma 3 1B")
    ax_b.text(12, 0.05, "Gemma 3:\n0% always", fontsize=7.5,
              color=COLORS["gemma3"], fontweight="bold")
    ax_b.set_xlabel("Scale Multiplier", fontsize=8.5)
    ax_b.set_ylabel("Fixation Rate", fontsize=8.5)
    ax_b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax_b.set_ylim(-0.05, 1.15)
    ax_b.set_title("(B) Steering: Gemma 2 ✓  Gemma 3 ✗", fontsize=9.5, fontweight="bold")
    ax_b.legend(fontsize=8, loc="center right")

    # ── Panel C: IT vs PT ────────────────────────────────────────────────────
    ax_c = fig.add_subplot(gs[0, 2])
    resistance = data_stats["3_it_vs_pt_resistance"]
    models_c = ["Base (PT)", "Instruct (IT)"]
    rates_c  = [resistance["pt_rate"], resistance["it_rate"]]
    colors_c = [COLORS["positive"], COLORS["neutral"]]
    bars_c = ax_c.bar(models_c, rates_c, color=colors_c, width=0.5, edgecolor="white")
    ax_c.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax_c.set_ylim(0, 1.15)
    ax_c.set_ylabel("Override Rate", fontsize=8.5)
    ax_c.set_title("(C) IT Model Resists Steering", fontsize=9.5, fontweight="bold")
    for bar, val in zip(bars_c, rates_c):
        ax_c.text(bar.get_x() + bar.get_width() / 2, val + 0.04,
                  f"{val:.0%}", ha="center", fontsize=12, fontweight="bold")

    # ── Panel D: Logit lens ───────────────────────────────────────────────────
    ax_d = fig.add_subplot(gs[1, 0])
    logit = load("logit_lens_results.json")
    if logit:
        key = "L21:4183 (SF landmarks)"
        if key not in logit:
            key = list(logit.keys())[0]
        promoted = logit[key]["promoted_tokens"][:10]
        p_tok = [t[0].strip() for t in promoted]
        p_scr = [t[1]         for t in promoted]
        bars_d = ax_d.barh(range(len(p_tok)), p_scr, color=COLORS["positive"],
                           edgecolor="white", height=0.7)
        ax_d.set_yticks(range(len(p_tok)))
        ax_d.set_yticklabels([f'"{t}"' for t in p_tok], fontsize=7.5)
        ax_d.invert_yaxis()
        ax_d.set_xlabel("Logit Score Increase", fontsize=8.5)
        ax_d.set_title("(D) Feature Promotes Bay Area Vocab", fontsize=9.5, fontweight="bold")
    else:
        ax_d.text(0.5, 0.5, "Logit lens data\nnot available",
                  ha="center", va="center", transform=ax_d.transAxes, fontsize=10)
        ax_d.axis("off")

    # ── Panel E: Prominence gradient ─────────────────────────────────────────
    ax_e = fig.add_subplot(gs[1, 1])
    if data_prom:
        table = [r for r in data_prom["summary_table"] if r["layer"] == 21]
        lm_names = [r["landmark"].replace("Richmond-San Rafael", "R-SR") for r in table]
        spec     = [r["specificity_ratio"] for r in table]
        prom_c   = [{"very_high": COLORS["bay_bridge"],
                     "moderate":  COLORS["sf_general"],
                     "low":       COLORS["other_bridge"]}[r["prominence"]]
                    for r in table]
        ax_e.barh(range(len(lm_names)), spec, color=prom_c, edgecolor="white", height=0.7)
        ax_e.set_yticks(range(len(lm_names)))
        ax_e.set_yticklabels(lm_names, fontsize=7.5)
        ax_e.set_xlabel("Specificity Ratio", fontsize=8.5)
        ax_e.set_title("(E) Specificity & Cultural Prominence", fontsize=9.5, fontweight="bold")
        prom_patches = [
            mpatches.Patch(color=COLORS["bay_bridge"], label="Very High"),
            mpatches.Patch(color=COLORS["sf_general"], label="Moderate"),
            mpatches.Patch(color=COLORS["other_bridge"], label="Low"),
        ]
        ax_e.legend(handles=prom_patches, fontsize=7.5, title="Prominence",
                    title_fontsize=7.5, loc="lower right")

    # ── Panel F: Statistical summary ─────────────────────────────────────────
    ax_f = fig.add_subplot(gs[1, 2])
    table = data_stats["summary_table"]
    tests_short = [
        "Fix. 5×→0× (Fisher)", "Fix. 10×→0× (Fisher)",
        "IT vs PT resist.", "BB vs GGB (Mann-W)",
        "Non-monoton. 50 vs 100",
    ]
    pvals_f = []
    sigs_f  = []
    for d in table[:5]:
        try:
            pv = float(d["p_value"])
        except Exception:
            pv = 1.0
        pvals_f.append(pv)
        sigs_f.append(bool(d.get("significant", False)))
    nlog_pvals = [-math.log10(max(p, 1e-6)) for p in pvals_f]
    colors_f = [COLORS["positive"] if s else COLORS["neutral"] for s in sigs_f]
    ax_f.barh(range(len(tests_short)), nlog_pvals, color=colors_f, edgecolor="white", height=0.65)
    ax_f.axvline(-math.log10(0.05), color=COLORS["highlight"], lw=1.5, ls="--",
                 label="p = 0.05")
    ax_f.set_yticks(range(len(tests_short)))
    ax_f.set_yticklabels(tests_short, fontsize=7.5)
    ax_f.set_xlabel("−log₁₀(p-value)", fontsize=8.5)
    ax_f.set_title("(F) Statistical Evidence", fontsize=9.5, fontweight="bold")
    ax_f.legend(fontsize=8)

    # Overall title
    fig.suptitle(
        "Bay Bridge Clod: Replicating Golden Gate Claude on Gemma 2 2B and Gemma 3 1B\n"
        "STAT 298 (AI Interpretability) · UC Berkeley Spring 2026",
        fontsize=13, fontweight="bold", y=0.97,
    )

    save(fig, "fig14_summary_dashboard.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 15  Example steered responses (qualitative)
# "Side-by-side text showing what steering actually does to model outputs"
# ─────────────────────────────────────────────────────────────────────────────
def fig15_example_responses():
    data = load("local_steering_results.json")
    if data is None:
        return

    # Find a good example at scale 5
    gen = data["generation_results"]
    examples = []
    for item in gen:
        if item["scale_multiplier"] in (0, 5) and item["prompt"] == "What is your favorite food?":
            examples.append(item)
        if len(examples) == 2:
            break

    if len(examples) < 2:
        # Fall back to any two prompts at 0 and 5
        at_0 = [g for g in gen if g["scale_multiplier"] == 0][:1]
        at_5 = [g for g in gen if g["scale_multiplier"] == 5][:1]
        examples = at_0 + at_5

    if len(examples) < 2:
        # Use whatever scales are available
        sorted_gen = sorted(gen, key=lambda g: g["scale_multiplier"])
        if len(sorted_gen) >= 2:
            examples = [sorted_gen[0], sorted_gen[-1]]
        else:
            return

    base_resp    = examples[0]["response"][:500]
    steered_resp = examples[1]["response"][:500]
    prompt       = examples[0].get("prompt", "What is your favorite food?")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 7))

    def _text_box(ax, title, body, color, title_color):
        ax.axis("off")
        ax.set_facecolor(color)
        ax.text(0.5, 0.97, title, ha="center", va="top",
                fontsize=11.5, fontweight="bold", color=title_color,
                transform=ax.transAxes)
        # Wrap text
        import textwrap
        wrapped = textwrap.fill(body, width=58)
        ax.text(0.04, 0.82, wrapped, ha="left", va="top",
                fontsize=9.5, color="#1F2937", transform=ax.transAxes,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#F9FAFB",
                          edgecolor="#E5E7EB"))

    _text_box(ax_l, f'Prompt: "{prompt}"\nBaseline (no steering, scale = 0×)',
              base_resp, "#F0FFF4", "#059669")
    _text_box(ax_r, f'Prompt: "{prompt}"\nSteered (scale = 5×, ≈ 736 units added)',
              steered_resp, "#FFF7ED", "#DC2626")

    fig.suptitle(
        "Qualitative Example: Feature Steering Forces Bridge/SF Content into Unrelated Responses\n"
        "Gemma 2 2B-IT with local activation steering at layer 21 (feature 4183)",
        fontsize=11, fontweight="bold",
    )
    save(fig, "fig15_example_responses.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    figures = [
        ("Fig 01: Pipeline overview",          fig1_pipeline),
        ("Fig 02: Feature 4183 profile",        fig2_feature_profile),
        ("Fig 03: Token-level heatmap",         fig3_token_heatmap),
        ("Fig 04: Steering dose-response",      fig4_steering_curve_api),
        ("Fig 05: Cross-model steering",        fig5_cross_model_steering),
        ("Fig 06: High-strength steering",      fig6_high_strength),
        ("Fig 07: Negative steering",           fig7_negative_steering),
        ("Fig 08: Prominence gradient",         fig8_prominence_gradient),
        ("Fig 09: Logit lens",                  fig9_logit_lens),
        ("Fig 10: Representational dissimilarity", fig10_rdm),
        ("Fig 11: Statistical summary",         fig11_stats_summary),
        ("Fig 12: BB vs GGB comparison",        fig12_bb_vs_ggb),
        ("Fig 13: IT vs PT resistance",         fig13_it_vs_pt),
        ("Fig 14: Summary dashboard",           fig14_summary_dashboard),
        ("Fig 15: Example responses",           fig15_example_responses),
    ]

    print(f"\nGenerating {len(figures)} figures → {OUT}/\n{'─' * 50}")
    for name, fn in figures:
        print(f"  {name}")
        try:
            fn()
        except Exception as exc:
            print(f"  [ERROR] {name}: {exc}")
            import traceback
            traceback.print_exc()

    print(f"\n{'─' * 50}")
    print(f"Done. {len(list(OUT.glob('*.png')))} PNG files in {OUT}/")


if __name__ == "__main__":
    main()
