"""
Generate poster-ready composite figures for RRR week presentation.

Creates:
  - results/poster_main_figure.png  (2x3 grid, 24x14 inches)
  - results/poster_summary_figure.png  (1x2, panels D and F)

Reads data from data/ JSON files; falls back to hardcoded confirmed results
when JSON parsing is tricky.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
DPI = 200

# Wong colorblind palette
CB_BLUE   = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN  = "#009E73"
CB_RED    = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_CYAN   = "#56B4E9"
CB_YELLOW = "#F0E442"
CB_BLACK  = "#000000"


def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"  [WARN] {filename} not found — using hardcoded fallback")
        return None
    with open(path) as f:
        return json.load(f)


# =========================================================================
# Data loading helpers  (with hardcoded fallbacks)
# =========================================================================

def get_activation_profile_data():
    """Panel A: Feature 4183 mean max-activation by category."""
    data = load_json("feature_4183_activation_profile.json")
    if data is not None:
        categories = {}
        for entry in data:
            cat = entry["category"]
            categories.setdefault(cat, []).append(entry["max_activation"])
        cat_means = {c: np.mean(v) for c, v in categories.items()}
    else:
        cat_means = {
            "Bay Bridge": 114.8,
            "Golden Gate Bridge": 126.6,
            "San Francisco general": 89.3,
            "Control (unrelated)": 0.0,
            "Other bridges (non-SF)": 1.9,
        }
    # Rename for display
    label_map = {
        "Bay Bridge": "Bay Bridge",
        "Golden Gate Bridge": "Golden Gate\nBridge",
        "San Francisco general": "SF General",
        "Control (unrelated)": "Control",
        "Other bridges (non-SF)": "Other\nBridges",
    }
    ordered_keys = ["Bay Bridge", "Golden Gate Bridge", "San Francisco general",
                    "Control (unrelated)", "Other bridges (non-SF)"]
    labels = [label_map.get(k, k) for k in ordered_keys]
    values = [cat_means.get(k, 0) for k in ordered_keys]
    return labels, values


def get_decomposition_data():
    """Panel B: Bay Bridge component features (layer 21, bay_multi)."""
    data = load_json("multi_text_bay_bridge_scan.json")
    if data is not None:
        layer21 = data["analysis_by_layer"].get("21", {})
        bay_multi = layer21.get("bay_multi", {})
        feats = []
        for fid, acts in bay_multi.items():
            avg_act = np.mean([a["activation"] for a in acts])
            feats.append((int(fid), avg_act, len(acts)))
        feats.sort(key=lambda x: -x[1])
        feats = feats[:8]  # top 8
    else:
        feats = [
            (275, 152.3, 5), (4183, 75.8, 5), (13779, 52.8, 5),
            (4069, 41.1, 5), (4918, 30.3, 4), (5038, 28.8, 2),
            (10460, 27.2, 3), (15712, 26.3, 4),
        ]
    labels = [f"F{f[0]}" for f in feats]
    values = [f[1] for f in feats]
    counts = [f[2] for f in feats]
    return labels, values, counts


def get_prominence_data():
    """Panel C: Prominence gradient — landmarks ordered by f4183 activation."""
    data = load_json("prominence_gradient_results.json")
    if data is not None:
        summary = data.get("summary_table", [])
        # Use layer 21 only, deduplicate
        rows_l21 = [r for r in summary if r["layer"] == 21]
        if not rows_l21:
            rows_l21 = summary
        seen = set()
        rows = []
        for r in rows_l21:
            if r["landmark"] not in seen:
                seen.add(r["landmark"])
                rows.append(r)
    else:
        rows = []

    # Also compute f4183 activation per landmark
    f4183_acts = {}
    if data is not None:
        for name, info in data.get("results_by_landmark", {}).items():
            max_act = 0
            for layer_key, layer_data in info.get("layers", {}).items():
                for tok in layer_data.get("parsed_tokens", []):
                    for feat in tok.get("features", []):
                        if feat["featureIndex"] == 4183:
                            max_act = max(max_act, feat["activation"])
            f4183_acts[name] = max_act
    else:
        f4183_acts = {
            "Bay Bridge": 181.0, "Golden Gate Bridge": 136.0,
            "Carquinez Bridge": 163.0, "Richmond-San Rafael Bridge": 151.0,
            "Dumbarton Bridge": 127.0, "Eiffel Tower": 0, "Statue of Liberty": 0,
            "Brooklyn Bridge": 0, "Tower Bridge": 0,
        }

    prominences = {}
    if rows:
        for r in rows:
            prominences[r["landmark"]] = r["prominence"]
    else:
        prominences = {
            "Eiffel Tower": "very_high", "Statue of Liberty": "very_high",
            "Golden Gate Bridge": "very_high", "Bay Bridge": "moderate",
            "Brooklyn Bridge": "moderate", "Tower Bridge": "moderate",
            "Richmond-San Rafael Bridge": "low", "Carquinez Bridge": "low",
            "Dumbarton Bridge": "low",
        }

    # Sort by f4183 activation descending
    landmarks = sorted(f4183_acts.keys(), key=lambda x: -f4183_acts[x])
    activations = [f4183_acts[l] for l in landmarks]
    proms = [prominences.get(l, "unknown") for l in landmarks]
    return landmarks, activations, proms


def get_local_steering_data():
    """Panel D: Fixation rate curve for Gemma 2."""
    # Use statistical_analysis.json (local_steering_results.json is incomplete)
    data = load_json("statistical_analysis.json")
    if data is not None:
        ci_data = data["1_fixation_rates_with_CIs"]
        scales = [d["scale_multiplier"] for d in ci_data]
        fixation = [d["rate"] for d in ci_data]
    else:
        scales = [0, 1, 3, 5, 10, 20, 50]
        fixation = [0.0, 0.0, 0.2, 0.8, 1.0, 1.0, 1.0]
    # Keyword counts not available in statistical_analysis.json; use confirmed values
    kw_counts = [0.0, 0.0, 0.0, 60.0, 82.2, 65.6, 48.8]
    return scales, fixation, kw_counts


def get_cross_model_data():
    """Panel E: Gemma 2 vs Gemma 3 fixation rates at each scale."""
    # Gemma 2 from statistical_analysis (local_steering_results.json is incomplete)
    g2_stats = load_json("statistical_analysis.json")
    g3 = load_json("gemma3_local_steering.json")

    g2_fix = {0: 0.0, 1: 0.0, 3: 0.2, 5: 0.8, 10: 1.0, 20: 1.0, 50: 1.0}
    if g2_stats is not None:
        for d in g2_stats["1_fixation_rates_with_CIs"]:
            g2_fix[d["scale_multiplier"]] = d["rate"]

    g3_fix = {0: 0.0, 1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0, 20: 0.0, 50: 0.0}
    if g3 is not None:
        for s in g3.get("summary_by_scale", []):
            g3_fix[s["scale_multiplier"]] = s["fixation_rate"]

    scales = [0, 1, 3, 5, 10, 20, 50]
    g2_vals = [g2_fix.get(s, 0) for s in scales]
    g3_vals = [g3_fix.get(s, 0) for s in scales]
    return scales, g2_vals, g3_vals


def get_negative_steering_data():
    """Panel F: SF keyword count vs negative scale."""
    data = load_json("negative_steering_results.json")
    if data is not None:
        sf_rows = [r for r in data.get("summary_by_type_and_scale", [])
                    if r["prompt_type"] == "sf"]
        sf_rows.sort(key=lambda x: x["scale_multiplier"])
        scales = [r["scale_multiplier"] for r in sf_rows]
        kw_counts = [r["avg_sf_keyword_count"] for r in sf_rows]
    else:
        scales = [-10, -5, -3, -1, 0]
        kw_counts = [0.0, 0.0, 0.0, 6.8, 14.6]
    return scales, kw_counts


# =========================================================================
# Main composite figure
# =========================================================================

def make_poster_figure():
    print("Generating poster main figure (2x3) ...")

    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    fig.subplots_adjust(hspace=0.38, wspace=0.30, top=0.88, bottom=0.08,
                        left=0.06, right=0.97)

    # Main title
    fig.suptitle(
        "Bay Bridge Clod: Cross-Architecture Feature Steering\n"
        "with Sparse Autoencoders",
        fontsize=22, fontweight="bold", y=0.97
    )
    # Author line
    fig.text(
        0.5, 0.915,
        "Jeremy Vale, Edward Fraser, Arul Murugan  —  UC Berkeley MIMS, STAT 298",
        ha="center", fontsize=14, fontstyle="italic", color="#444444"
    )

    # ----- Panel A: Feature 4183 activation profile -----------------------
    ax = axes[0, 0]
    labels, values = get_activation_profile_data()
    colors = [CB_BLUE, CB_ORANGE, CB_GREEN, "#999999", CB_PURPLE]
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Mean Max Activation", fontsize=14)
    ax.set_title("A.  Feature 4183 Activation Profile", fontsize=16,
                 fontweight="bold", loc="left")
    ax.tick_params(axis="both", labelsize=12)
    # Value labels on bars
    for bar, val in zip(bars, values):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=11,
                    fontweight="bold")
    ax.set_ylim(0, max(values) * 1.15)

    # ----- Panel B: Bay Bridge decomposition ------------------------------
    ax = axes[0, 1]
    feat_labels, feat_vals, feat_counts = get_decomposition_data()
    # Color f4183 differently
    bar_colors = [CB_RED if "4183" in l else CB_CYAN for l in feat_labels]
    bars = ax.barh(feat_labels[::-1], feat_vals[::-1],
                   color=bar_colors[::-1], edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Mean Activation (across 5 texts)", fontsize=14)
    ax.set_title("B.  Bay Bridge Feature Decomposition (Layer 21)",
                 fontsize=16, fontweight="bold", loc="left")
    ax.tick_params(axis="both", labelsize=12)
    # Value labels
    for bar, val in zip(bars, feat_vals[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.0f}", ha="left", va="center", fontsize=11)
    ax.set_xlim(0, max(feat_vals) * 1.2)

    # ----- Panel C: Prominence gradient -----------------------------------
    ax = axes[0, 2]
    landmarks, activations, proms = get_prominence_data()
    prom_colors = {
        "very_high": CB_ORANGE,
        "moderate": CB_BLUE,
        "low": CB_GREEN,
    }
    colors_c = [prom_colors.get(p, "#999999") for p in proms]
    # Shorten landmark names for display
    short_names = {
        "Richmond-San Rafael Bridge": "Richmond-\nSan Rafael",
        "Golden Gate Bridge": "Golden Gate",
        "Statue of Liberty": "Statue of\nLiberty",
        "Eiffel Tower": "Eiffel\nTower",
        "Brooklyn Bridge": "Brooklyn",
        "Tower Bridge": "Tower",
        "Carquinez Bridge": "Carquinez",
        "Dumbarton Bridge": "Dumbarton",
        "Bay Bridge": "Bay Bridge",
    }
    display_names = [short_names.get(l, l) for l in landmarks]
    bars = ax.bar(range(len(landmarks)), activations, color=colors_c,
                  edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(landmarks)))
    ax.set_xticklabels(display_names, fontsize=10, rotation=35, ha="right")
    ax.set_ylabel("Feature 4183 Max Activation", fontsize=14)
    ax.set_title("C.  Prominence Gradient Across Landmarks",
                 fontsize=16, fontweight="bold", loc="left")
    ax.tick_params(axis="y", labelsize=12)
    # Legend for prominence
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=CB_ORANGE, label="Very High"),
        Patch(facecolor=CB_BLUE, label="Moderate"),
        Patch(facecolor=CB_GREEN, label="Low"),
    ]
    ax.legend(handles=legend_elements, title="Cultural Prominence",
              fontsize=11, title_fontsize=12, loc="upper right")
    # Value labels
    for bar, val in zip(bars, activations):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=10,
                    fontweight="bold")
    ax.set_ylim(0, max(activations) * 1.15 if max(activations) > 0 else 10)

    # ----- Panel D: Local steering fixation curve -------------------------
    ax = axes[1, 0]
    scales, fixation, kw_counts = get_local_steering_data()

    color_fix = CB_BLUE
    color_kw = CB_RED
    ax.plot(scales, fixation, "o-", color=color_fix, linewidth=2.5,
            markersize=9, label="Fixation Rate", zorder=5)
    ax.set_xlabel("Steering Multiplier (x)", fontsize=14)
    ax.set_ylabel("Fixation Rate", fontsize=14, color=color_fix)
    ax.tick_params(axis="y", labelcolor=color_fix, labelsize=12)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("D.  Local Steering Fixation Curve (Gemma 2)",
                 fontsize=16, fontweight="bold", loc="left")

    # Mark the 5x sweet spot
    idx_5x = scales.index(5) if 5 in scales else None
    if idx_5x is not None:
        ax.annotate(
            "5x sweet spot\n(80% fixation)",
            xy=(5, fixation[idx_5x]),
            xytext=(12, 0.45),
            fontsize=12, fontweight="bold", color=CB_RED,
            arrowprops=dict(arrowstyle="->", color=CB_RED, lw=2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_RED,
                      alpha=0.9),
        )

    # Secondary y-axis for keyword count
    ax2 = ax.twinx()
    ax2.plot(scales, kw_counts, "s--", color=color_kw, linewidth=2,
             markersize=7, alpha=0.7, label="Avg Keyword Count")
    ax2.set_ylabel("Avg SF Keyword Count", fontsize=14, color=color_kw)
    ax2.tick_params(axis="y", labelcolor=color_kw, labelsize=12)
    ax2.set_ylim(-5, max(kw_counts) * 1.3 if max(kw_counts) > 0 else 100)

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right",
              fontsize=11)

    # ----- Panel E: Cross-model comparison --------------------------------
    ax = axes[1, 1]
    scales_e, g2_vals, g3_vals = get_cross_model_data()
    x = np.arange(len(scales_e))
    width = 0.35
    bars_g2 = ax.bar(x - width / 2, g2_vals, width, label="Gemma 2 (2B)",
                     color=CB_BLUE, edgecolor="white", linewidth=0.8)
    bars_g3 = ax.bar(x + width / 2, g3_vals, width, label="Gemma 3 (1B)",
                     color=CB_ORANGE, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x" for s in scales_e], fontsize=12)
    ax.set_xlabel("Steering Multiplier", fontsize=14)
    ax.set_ylabel("Fixation Rate", fontsize=14)
    ax.set_ylim(0, 1.15)
    ax.set_title("E.  Cross-Model Steering Comparison",
                 fontsize=16, fontweight="bold", loc="left")
    ax.legend(fontsize=12, loc="upper left")
    ax.tick_params(axis="both", labelsize=12)

    # Annotation: Gemma 3 never fixates
    ax.annotate(
        "Gemma 3: 0% fixation\nat all scales",
        xy=(x[4] + width / 2, 0.02),
        xytext=(x[4] + 0.8, 0.55),
        fontsize=12, fontweight="bold", color=CB_RED,
        arrowprops=dict(arrowstyle="->", color=CB_RED, lw=2),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_RED, alpha=0.9),
    )

    # ----- Panel F: Negative steering -------------------------------------
    ax = axes[1, 2]
    neg_scales, neg_kw = get_negative_steering_data()
    ax.plot(neg_scales, neg_kw, "o-", color=CB_RED, linewidth=2.5,
            markersize=10, zorder=5)
    ax.fill_between(neg_scales, neg_kw, alpha=0.15, color=CB_RED)
    ax.set_xlabel("Steering Multiplier (x)", fontsize=14)
    ax.set_ylabel("Avg SF Keyword Count", fontsize=14)
    ax.set_title("F.  Negative Steering Erases SF Knowledge",
                 fontsize=16, fontweight="bold", loc="left")
    ax.tick_params(axis="both", labelsize=12)

    # Mark the erasure point at -3x
    idx_neg3 = None
    for i, s in enumerate(neg_scales):
        if s == -3:
            idx_neg3 = i
            break
    if idx_neg3 is not None:
        ax.annotate(
            "SF erased at -3x\n(0 keywords)",
            xy=(-3, neg_kw[idx_neg3] + 0.3),
            xytext=(-8, 10),
            fontsize=12, fontweight="bold", color=CB_BLUE,
            arrowprops=dict(arrowstyle="->", color=CB_BLUE, lw=2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE,
                      alpha=0.9),
        )

    # Baseline annotation at 0x
    idx_0 = None
    for i, s in enumerate(neg_scales):
        if s == 0:
            idx_0 = i
            break
    if idx_0 is not None:
        ax.annotate(
            f"Baseline: {neg_kw[idx_0]:.1f}",
            xy=(0, neg_kw[idx_0]),
            xytext=(-2, neg_kw[idx_0] + 4),
            fontsize=11, ha="center",
            arrowprops=dict(arrowstyle="->", color="#666666", lw=1.5),
        )

    ax.set_ylim(-1, max(neg_kw) * 1.5 if max(neg_kw) > 0 else 20)

    # Save
    path = os.path.join(RESULTS_DIR, "poster_main_figure.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {path}")


# =========================================================================
# Summary figure (panels D and F only)
# =========================================================================

def make_summary_figure():
    print("Generating poster summary figure (D + F) ...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.subplots_adjust(wspace=0.35, top=0.85, bottom=0.12,
                        left=0.08, right=0.95)

    fig.suptitle(
        "Bay Bridge Clod: Steering Highlights",
        fontsize=20, fontweight="bold", y=0.96
    )
    fig.text(
        0.5, 0.89,
        "Jeremy Vale, Edward Fraser, Arul Murugan  —  UC Berkeley MIMS, STAT 298",
        ha="center", fontsize=12, fontstyle="italic", color="#444444"
    )

    # ----- Panel D: Local steering fixation curve -------------------------
    ax = axes[0]
    scales, fixation, kw_counts = get_local_steering_data()

    color_fix = CB_BLUE
    color_kw = CB_RED
    ax.plot(scales, fixation, "o-", color=color_fix, linewidth=2.5,
            markersize=9, label="Fixation Rate", zorder=5)
    ax.set_xlabel("Steering Multiplier (x)", fontsize=14)
    ax.set_ylabel("Fixation Rate", fontsize=14, color=color_fix)
    ax.tick_params(axis="y", labelcolor=color_fix, labelsize=12)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("D.  Local Steering Fixation Curve (Gemma 2)",
                 fontsize=16, fontweight="bold", loc="left")

    idx_5x = scales.index(5) if 5 in scales else None
    if idx_5x is not None:
        ax.annotate(
            "5x sweet spot\n(80% fixation)",
            xy=(5, fixation[idx_5x]),
            xytext=(15, 0.45),
            fontsize=12, fontweight="bold", color=CB_RED,
            arrowprops=dict(arrowstyle="->", color=CB_RED, lw=2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_RED,
                      alpha=0.9),
        )

    ax2 = ax.twinx()
    ax2.plot(scales, kw_counts, "s--", color=color_kw, linewidth=2,
             markersize=7, alpha=0.7, label="Avg Keyword Count")
    ax2.set_ylabel("Avg SF Keyword Count", fontsize=14, color=color_kw)
    ax2.tick_params(axis="y", labelcolor=color_kw, labelsize=12)
    ax2.set_ylim(-5, max(kw_counts) * 1.3 if max(kw_counts) > 0 else 100)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right",
              fontsize=11)

    # ----- Panel F: Negative steering -------------------------------------
    ax = axes[1]
    neg_scales, neg_kw = get_negative_steering_data()
    ax.plot(neg_scales, neg_kw, "o-", color=CB_RED, linewidth=2.5,
            markersize=10, zorder=5)
    ax.fill_between(neg_scales, neg_kw, alpha=0.15, color=CB_RED)
    ax.set_xlabel("Steering Multiplier (x)", fontsize=14)
    ax.set_ylabel("Avg SF Keyword Count", fontsize=14)
    ax.set_title("F.  Negative Steering Erases SF Knowledge",
                 fontsize=16, fontweight="bold", loc="left")
    ax.tick_params(axis="both", labelsize=12)

    idx_neg3 = None
    for i, s in enumerate(neg_scales):
        if s == -3:
            idx_neg3 = i
            break
    if idx_neg3 is not None:
        ax.annotate(
            "SF erased at -3x\n(0 keywords)",
            xy=(-3, neg_kw[idx_neg3] + 0.3),
            xytext=(-8, 10),
            fontsize=12, fontweight="bold", color=CB_BLUE,
            arrowprops=dict(arrowstyle="->", color=CB_BLUE, lw=2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE,
                      alpha=0.9),
        )

    idx_0 = None
    for i, s in enumerate(neg_scales):
        if s == 0:
            idx_0 = i
            break
    if idx_0 is not None:
        ax.annotate(
            f"Baseline: {neg_kw[idx_0]:.1f}",
            xy=(0, neg_kw[idx_0]),
            xytext=(-2, neg_kw[idx_0] + 4),
            fontsize=11, ha="center",
            arrowprops=dict(arrowstyle="->", color="#666666", lw=1.5),
        )

    ax.set_ylim(-1, max(neg_kw) * 1.5 if max(neg_kw) > 0 else 20)

    # Save
    path = os.path.join(RESULTS_DIR, "poster_summary_figure.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {path}")


# =========================================================================
if __name__ == "__main__":
    make_poster_figure()
    make_summary_figure()
    print("\nDone!")
