"""
Experiment 12: Generate publication-quality figures for the Bay Bridge Clod poster/report.

Reads data from data/ and saves figures to results/.
No API calls needed — purely offline visualization.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
DPI = 200

# Colorblind-friendly palette (Wong 2011 / IBM Design Library)
CB_BLUE = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN = "#009E73"
CB_RED = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_CYAN = "#56B4E9"
CB_YELLOW = "#F0E442"
CB_BLACK = "#000000"

CATEGORY_COLORS = {
    "Bay Bridge": CB_BLUE,
    "Golden Gate Bridge": CB_ORANGE,
    "San Francisco general": CB_GREEN,
    "Control (unrelated)": CB_RED,
    "Other bridges (non-SF)": CB_PURPLE,
}

# Shorter display labels for categories
CATEGORY_SHORT = {
    "Bay Bridge": "Bay Bridge",
    "Golden Gate Bridge": "Golden Gate",
    "San Francisco general": "SF General",
    "Control (unrelated)": "Control",
    "Other bridges (non-SF)": "Other Bridges",
}

# ---------------------------------------------------------------------------
# Helper: load JSON
# ---------------------------------------------------------------------------
def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"  [SKIP] {filename} not found")
        return None
    with open(path) as f:
        return json.load(f)


# ===================================================================
# Figure 1: Feature 4183 Activation Profile (bar chart)
# ===================================================================
def make_fig1():
    print("Generating Figure 1: Feature 4183 Activation Profile ...")
    data = load_json("feature_4183_activation_profile.json")
    if data is None:
        return

    # Group by category
    cat_activations = defaultdict(list)
    for item in data:
        cat_activations[item["category"]].append(item["max_activation"])

    # Desired ordering
    cat_order = [
        "Bay Bridge",
        "Golden Gate Bridge",
        "San Francisco general",
        "Control (unrelated)",
        "Other bridges (non-SF)",
    ]

    labels = []
    means = []
    stds = []
    colors = []
    for cat in cat_order:
        vals = cat_activations[cat]
        labels.append(CATEGORY_SHORT[cat])
        means.append(np.mean(vals))
        stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
        colors.append(CATEGORY_COLORS[cat])

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="white",
                  linewidth=0.8, width=0.6, error_kw=dict(lw=1.5, capthick=1.2))

    # Annotate bar values
    for bar, m in zip(bars, means):
        if m > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                    f"{m:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Mean Max Activation", fontsize=12)
    ax.set_title("Feature 4183 Activation by Text Category", fontsize=14, fontweight="bold")
    ax.set_ylim(bottom=0, top=max(means) * 1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig1_feature_4183_profile.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===================================================================
# Figure 2: Layer-wise Max Activation Heatmap (Bay Bridge)
# ===================================================================
def make_fig2():
    print("Generating Figure 2: Layer-wise Max Activation Heatmap ...")
    data = load_json("bay_bridge_topk_all_layers.json")
    if data is None:
        return

    records = data["parsed_records"]
    focus_tokens = [" Bay", " Bridge", " San", " Francisco", " Oakland"]
    num_layers = data["metadata"]["num_layers"]  # 26

    # Build matrix: rows=layers, cols=focus tokens
    # For each (layer, token) find the maximum activation across all features
    mat = np.zeros((num_layers, len(focus_tokens)))
    for rec in records:
        layer = rec["layer"]
        token = rec["token"]
        if token in focus_tokens:
            col = focus_tokens.index(token)
            # For tokens that appear multiple times (e.g., " San" at pos 4 and 10),
            # we take the max across all positions
            mat[layer, col] = max(mat[layer, col], rec["activation"])

    fig, ax = plt.subplots(figsize=(7, 9))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", interpolation="nearest")

    ax.set_xticks(np.arange(len(focus_tokens)))
    ax.set_xticklabels([t.strip() for t in focus_tokens], fontsize=11, fontweight="bold")
    ax.set_yticks(np.arange(num_layers))
    ax.set_yticklabels([str(i) for i in range(num_layers)], fontsize=8)
    ax.set_ylabel("Layer", fontsize=12)
    ax.set_xlabel("Token", fontsize=12)
    ax.set_title("Max Feature Activation by Layer and Token\n(Bay Bridge text)",
                 fontsize=13, fontweight="bold")

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.04)
    cbar.set_label("Max Activation", fontsize=11)

    # Annotate cells with values > 0
    for i in range(num_layers):
        for j in range(len(focus_tokens)):
            val = mat[i, j]
            if val > 0:
                text_color = "white" if val > mat.max() * 0.6 else "black"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        fontsize=6, color=text_color, fontweight="bold")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig2_bay_bridge_layer_heatmap.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===================================================================
# Figure 3: Bay Bridge vs GGB Feature Overlap at Layer 21
# ===================================================================
def make_fig3():
    print("Generating Figure 3: BB vs GGB Feature Overlap ...")
    bb_data = load_json("bay_bridge_topk_all_layers.json")
    ggb_data = load_json("ggb_topk_all_layers.json")
    if bb_data is None or ggb_data is None:
        return

    # BB: top 20 features at layer 21 (by activation, unique feature indices)
    bb_records = [r for r in bb_data["parsed_records"] if r["layer"] == 21]
    bb_feat_max = defaultdict(float)
    for r in bb_records:
        bb_feat_max[r["feature_index"]] = max(bb_feat_max[r["feature_index"]], r["activation"])
    bb_top20_items = sorted(bb_feat_max.items(), key=lambda x: x[1], reverse=True)[:20]
    bb_top20 = set(f for f, _ in bb_top20_items)

    # GGB: top 20 features at layer 21
    ggb_layer21 = ggb_data["layers"][21]["parsed"]["token_results"]
    ggb_feat_max = defaultdict(float)
    for tok in ggb_layer21:
        for feat in tok["features"]:
            fi = feat["feature_index"]
            ggb_feat_max[fi] = max(ggb_feat_max[fi], feat["activation"])
    ggb_top20_items = sorted(ggb_feat_max.items(), key=lambda x: x[1], reverse=True)[:20]
    ggb_top20 = set(f for f, _ in ggb_top20_items)

    shared = bb_top20 & ggb_top20
    bb_only = bb_top20 - ggb_top20
    ggb_only = ggb_top20 - bb_top20

    # --- Build a grouped comparison chart ---
    all_features = sorted(shared | bb_only | ggb_only)

    # For each feature, get its max activation in BB and GGB
    bb_acts = []
    ggb_acts = []
    feat_labels = []
    feat_categories = []  # 'shared', 'bb_only', 'ggb_only'

    # Sort: shared first, then BB-only, then GGB-only, each sorted by activation
    def sort_group(feats, primary_dict, label):
        return sorted(feats, key=lambda f: primary_dict.get(f, 0), reverse=True), label

    groups = [
        (sorted(shared, key=lambda f: max(bb_feat_max.get(f, 0), ggb_feat_max.get(f, 0)), reverse=True), "Shared"),
        (sorted(bb_only, key=lambda f: bb_feat_max.get(f, 0), reverse=True), "Bay Bridge only"),
        (sorted(ggb_only, key=lambda f: ggb_feat_max.get(f, 0), reverse=True), "GGB only"),
    ]

    for feats, cat in groups:
        for f in feats:
            feat_labels.append(str(f))
            bb_acts.append(bb_feat_max.get(f, 0))
            ggb_acts.append(ggb_feat_max.get(f, 0))
            feat_categories.append(cat)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(feat_labels))
    w = 0.35
    bars_bb = ax.bar(x - w / 2, bb_acts, w, label="Bay Bridge", color=CB_BLUE, edgecolor="white", linewidth=0.5)
    bars_ggb = ax.bar(x + w / 2, ggb_acts, w, label="Golden Gate Bridge", color=CB_ORANGE, edgecolor="white", linewidth=0.5)

    # Add background shading for groups
    group_boundaries = []
    current_cat = feat_categories[0]
    start = 0
    for i, cat in enumerate(feat_categories):
        if cat != current_cat:
            group_boundaries.append((start, i - 1, current_cat))
            current_cat = cat
            start = i
    group_boundaries.append((start, len(feat_categories) - 1, current_cat))

    bg_colors = {"Shared": "#E8F5E9", "Bay Bridge only": "#E3F2FD", "GGB only": "#FFF3E0"}
    for s, e, cat in group_boundaries:
        ax.axvspan(s - 0.5, e + 0.5, alpha=0.3, color=bg_colors[cat], zorder=0)
        mid = (s + e) / 2
        ax.text(mid, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 250, cat,
                ha="center", va="bottom", fontsize=9, fontstyle="italic", color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels(feat_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Max Activation", fontsize=12)
    ax.set_xlabel("Feature Index (Layer 21)", fontsize=12)
    ax.set_title("Bay Bridge vs Golden Gate Bridge: Top-20 Feature Overlap (Layer 21)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)

    # Recompute y-limit after data
    ymax = max(max(bb_acts), max(ggb_acts))
    ax.set_ylim(0, ymax * 1.25)

    # Re-draw group labels at top
    for s, e, cat in group_boundaries:
        mid = (s + e) / 2
        ax.text(mid, ymax * 1.12, cat, ha="center", va="bottom",
                fontsize=9, fontstyle="italic", color="#555555", fontweight="bold")

    # Summary annotation
    summary_text = f"Shared: {len(shared)}  |  BB-only: {len(bb_only)}  |  GGB-only: {len(ggb_only)}"
    ax.text(0.5, 0.97, summary_text, transform=ax.transAxes, ha="center", va="top",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig3_bb_vs_ggb_features.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===================================================================
# Figure 4: Feature Decomposition Diagram
# ===================================================================
def make_fig4():
    print("Generating Figure 4: Feature Decomposition ...")
    bb_data = load_json("bay_bridge_topk_all_layers.json")
    multi_data = load_json("multi_text_bay_bridge_scan.json")
    if bb_data is None or multi_data is None:
        return

    # Component features and their roles
    # We'll use the multi-text mean activation for robustness
    components = {
        "Bay-lexical\n(L20: 12519)": {"layer": "20", "feat": "12519", "source": "bay"},
        "Bay-lexical\n(L21: 275)":   {"layer": "21", "feat": "275",   "source": "bay"},
        "Bay-lexical\n(L22: 16278)": {"layer": "22", "feat": "16278", "source": "bay"},
        "Bridge-semantic\n(L20: 6492)":  {"layer": "20", "feat": "6492",  "source": "bridge"},
        "Bridge-semantic\n(L21: 11332)": {"layer": "21", "feat": "11332", "source": "bridge"},
        "Bridge-semantic\n(L22: 3077)":  {"layer": "22", "feat": "3077",  "source": "bridge"},
        "Shared SF\n(L21: 4183)":        {"layer": "21", "feat": "4183",  "source": "both"},
    }

    labels = []
    mean_acts = []
    bar_colors = []
    role_colors = {
        "bay": CB_CYAN,       # light blue for Bay-lexical
        "bridge": CB_ORANGE,   # orange for Bridge-semantic
        "both": CB_GREEN,      # green for shared SF
    }

    for label, info in components.items():
        layer = info["layer"]
        feat = info["feat"]
        source = info["source"]
        layer_data = multi_data["analysis_by_layer"][layer]

        # Try bay_multi first, then bridge_multi
        activations = []
        if feat in layer_data["bay_multi"]:
            activations.extend([x["activation"] for x in layer_data["bay_multi"][feat]])
        if feat in layer_data["bridge_multi"]:
            activations.extend([x["activation"] for x in layer_data["bridge_multi"][feat]])
        # Deduplicate — for features that appear in both, use the maximum per text
        if activations:
            mean_act = np.mean(activations)
        else:
            # Fallback: check parsed_records from bay bridge topk
            recs = [r for r in bb_data["parsed_records"]
                    if r["layer"] == int(layer) and r["feature_index"] == int(feat)]
            mean_act = np.mean([r["activation"] for r in recs]) if recs else 0

        labels.append(label)
        mean_acts.append(mean_act)
        bar_colors.append(role_colors[source])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(labels))
    bars = ax.bar(x, mean_acts, color=bar_colors, edgecolor="white", linewidth=0.8, width=0.65)

    # Annotate values
    for bar, m in zip(bars, mean_acts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{m:.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, ha="center")
    ax.set_ylabel("Mean Activation (across 5 Bay Bridge texts)", fontsize=11)
    ax.set_title('How "Bay Bridge" Decomposes into Component Features',
                 fontsize=14, fontweight="bold")

    # Add vertical separators between groups
    ax.axvline(x=2.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axvline(x=5.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    # Group labels
    ax.text(1, -0.18, "Bay-lexical features", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=10, fontweight="bold", color=CB_CYAN)
    ax.text(4, -0.18, "Bridge-semantic features", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=10, fontweight="bold", color=CB_ORANGE)
    ax.text(6, -0.18, "Shared SF", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=10, fontweight="bold", color=CB_GREEN)

    # Legend
    legend_handles = [
        mpatches.Patch(color=CB_CYAN, label="Bay-lexical (fires on 'Bay' token)"),
        mpatches.Patch(color=CB_ORANGE, label="Bridge-semantic (fires on 'Bridge' token)"),
        mpatches.Patch(color=CB_GREEN, label="Shared SF context (fires broadly)"),
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="upper right")

    ax.set_ylim(0, max(mean_acts) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    out = os.path.join(RESULTS_DIR, "fig4_feature_decomposition.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===================================================================
# Figure 5: Steering Results — Fixation Rate vs Strength
# ===================================================================
def make_fig5():
    print("Generating Figure 5: Steering Results ...")
    data = load_json("steering_quick_test.json")
    if data is None:
        return

    # Group by strength: compute fixation rate (fraction with has_keywords=True)
    strength_results = defaultdict(list)
    for item in data:
        strength_results[item["strength"]].append(item["has_keywords"])

    strengths = sorted(strength_results.keys())
    fixation_rates = []
    prompt_counts = []
    for s in strengths:
        outcomes = strength_results[s]
        fixation_rates.append(sum(outcomes) / len(outcomes))
        prompt_counts.append(len(outcomes))

    fig, ax = plt.subplots(figsize=(7, 5))

    # Bar chart of fixation rates
    bar_colors = [CB_BLUE if s == 0 else CB_ORANGE if s <= 20 else CB_RED for s in strengths]
    bars = ax.bar([str(s) for s in strengths], fixation_rates, color=bar_colors,
                  edgecolor="white", linewidth=0.8, width=0.55)

    # Annotate with fraction
    for bar, rate, s, n in zip(bars, fixation_rates, strengths, prompt_counts):
        count = int(rate * n)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{count}/{n}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlabel("Steering Strength (feature 4183)", fontsize=12)
    ax.set_ylabel("Fixation Rate\n(fraction of responses mentioning Bay Bridge / SF)", fontsize=11)
    ax.set_title("Effect of Feature 4183 Steering on Response Content",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0, color="gray", linewidth=0.5)

    # Add baseline annotation
    ax.annotate("Baseline\n(no steering)", xy=(0, fixation_rates[0]),
                xytext=(0.5, 0.5), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="gray"),
                fontsize=9, color="gray", ha="center")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig5_steering_fixation.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Experiment 12: Generating publication-quality figures")
    print("=" * 60)
    print()

    make_fig1()
    print()
    make_fig2()
    print()
    make_fig3()
    print()
    make_fig4()
    print()
    make_fig5()

    print()
    print("=" * 60)
    print("All figures generated. Check results/ directory.")
    print("=" * 60)
