"""
Experiment 13: Updated figures incorporating local steering and multi-feature results.

Generates Figures 6-9 for the Bay Bridge Clod project:
  - Fig 6: Local steering fixation curve
  - Fig 7: Comparison of steering methods
  - Fig 8: Multi-feature steering results
  - Fig 9: Steering effect spectrum (the money figure)

Reads data from data/ and saves figures to results/.
No API calls needed — purely offline visualization.
"""

import json
import os
import textwrap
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


# =========================================================================
# Figure 6: Local Steering Fixation Curve
# =========================================================================
def fig6_local_steering_curve():
    print("Generating Figure 6: Local Steering Fixation Curve ...")
    data = load_json("local_steering_results.json")
    if data is None:
        return

    summary = data["summary_by_scale"]

    scales = [s["scale_multiplier"] for s in summary]
    fixation_rates = [s["fixation_rate"] * 100 for s in summary]
    avg_kw = [s["avg_keyword_count"] for s in summary]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Primary axis: fixation rate
    color1 = CB_BLUE
    line1 = ax1.plot(
        scales, fixation_rates,
        color=color1, marker="o", linewidth=2.5, markersize=8,
        label="Fixation Rate", zorder=5
    )
    ax1.set_xlabel("Scale (x max activation)", fontsize=13)
    ax1.set_ylabel("Fixation Rate (%)", fontsize=13, color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(-5, 110)
    ax1.set_xticks(scales)
    ax1.set_xticklabels([f"{s}x" for s in scales])

    # Secondary axis: average keyword count
    ax2 = ax1.twinx()
    color2 = CB_ORANGE
    line2 = ax2.plot(
        scales, avg_kw,
        color=color2, marker="s", linewidth=2, markersize=7,
        linestyle="--", label="Avg Keyword Count", zorder=4
    )
    ax2.set_ylabel("Avg Keyword Count per Response", fontsize=13, color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)

    # Annotate sweet spot at 5x
    sweet_idx = scales.index(5)
    ax1.annotate(
        "Sweet spot\n(5x)",
        xy=(5, fixation_rates[sweet_idx]),
        xytext=(12, fixation_rates[sweet_idx] + 15),
        fontsize=11, fontweight="bold",
        color=CB_RED,
        arrowprops=dict(
            arrowstyle="->", color=CB_RED, lw=1.8,
            connectionstyle="arc3,rad=0.2"
        ),
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e0", ec=CB_RED, alpha=0.9),
    )

    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center left", fontsize=10,
               framealpha=0.9, edgecolor="#cccccc")

    ax1.set_title(
        "Figure 6: Local TransformerLens Steering — Fixation Curve",
        fontsize=14, fontweight="bold", pad=12
    )

    fig.tight_layout()
    outpath = os.path.join(RESULTS_DIR, "fig6_local_steering_curve.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {outpath}")


# =========================================================================
# Figure 7: Comparison of Steering Methods
# =========================================================================
def fig7_method_comparison():
    print("Generating Figure 7: Comparison of Steering Methods ...")

    # --- API Chat (steering_quick_test.json) ---
    chat_data = load_json("steering_quick_test.json")
    # --- API Completion (high_strength_steering.json) ---
    completion_data = load_json("high_strength_steering.json")
    # --- Local TransformerLens (local_steering_results.json) ---
    local_data = load_json("local_steering_results.json")

    if any(d is None for d in [chat_data, completion_data, local_data]):
        return

    # Parse API Chat: aggregate by strength
    chat_by_strength = defaultdict(list)
    for entry in chat_data:
        chat_by_strength[entry["strength"]].append(entry["has_keywords"])
    chat_strengths_wanted = [0, 20, 40, 80]
    chat_rates = []
    chat_labels = []
    for s in chat_strengths_wanted:
        vals = chat_by_strength.get(s, [])
        rate = (sum(vals) / len(vals) * 100) if vals else 0
        chat_rates.append(rate)
        chat_labels.append(f"{s}")

    # Parse API Completion: from summary
    comp_summary = {
        s["strength"]: s["fixation_rate"] * 100
        for s in completion_data["summary_completion_by_strength"]
    }
    comp_strengths_wanted = [0, 50, 100, 200]
    comp_rates = [comp_summary.get(s, 0) for s in comp_strengths_wanted]
    comp_labels = [f"{s}" for s in comp_strengths_wanted]

    # Parse Local: from summary
    local_summary = {
        s["scale_multiplier"]: s["fixation_rate"] * 100
        for s in local_data["summary_by_scale"]
    }
    local_scales_wanted = [0, 5, 10, 20]
    local_rates = [local_summary.get(s, 0) for s in local_scales_wanted]
    local_labels = [f"{s}x" for s in local_scales_wanted]

    # Build grouped bar chart
    n_groups = 4  # each method has 4 data points
    x = np.arange(n_groups)
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width, chat_rates, width, label="API Chat",
                   color=CB_BLUE, edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x, comp_rates, width, label="API Completion",
                   color=CB_ORANGE, edgecolor="white", linewidth=0.8)
    bars3 = ax.bar(x + width, local_rates, width, label="Local TransformerLens",
                   color=CB_GREEN, edgecolor="white", linewidth=0.8)

    # Labels above bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5,
                        f"{h:.0f}%", ha="center", va="bottom", fontsize=8,
                        fontweight="bold")

    # X-axis labels — show each method's scale
    group_labels = []
    for i in range(n_groups):
        group_labels.append(
            f"Chat: {chat_labels[i]}\n"
            f"Comp: {comp_labels[i]}\n"
            f"Local: {local_labels[i]}"
        )
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=9)
    ax.set_xlabel("Steering Strength (per method)", fontsize=12)
    ax.set_ylabel("Fixation Rate (%)", fontsize=13)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9, edgecolor="#cccccc")

    ax.set_title(
        "Figure 7: Fixation Rate Across Steering Methods",
        fontsize=14, fontweight="bold", pad=12
    )

    fig.tight_layout()
    outpath = os.path.join(RESULTS_DIR, "fig7_method_comparison.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {outpath}")


# =========================================================================
# Figure 8: Multi-Feature Steering Results
# =========================================================================
def fig8_multi_feature_steering():
    print("Generating Figure 8: Multi-Feature Steering Results ...")
    data = load_json("multi_feature_steering.json")
    if data is None:
        return

    # Aggregate by combination
    combo_stats = {}
    for entry in data:
        combo = entry["combination"]
        if combo not in combo_stats:
            combo_stats[combo] = {
                "total": 0,
                "fixated": 0,
                "n_features": len(entry["features"]),
                "features_desc": combo,
            }
        combo_stats[combo]["total"] += 1
        if entry["keyword_count"] > 0:
            combo_stats[combo]["fixated"] += 1

    combos = list(combo_stats.keys())
    fixation_rates = [
        combo_stats[c]["fixated"] / combo_stats[c]["total"] * 100
        for c in combos
    ]
    n_features = [combo_stats[c]["n_features"] for c in combos]

    # Color by number of features
    feat_color_map = {1: CB_BLUE, 2: CB_ORANGE, 3: CB_RED}
    colors = [feat_color_map.get(n, CB_PURPLE) for n in n_features]

    # Short labels
    short_labels = [c.split(":")[0].strip() for c in combos]
    long_labels = [c.split(":", 1)[1].strip() if ":" in c else c for c in combos]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(short_labels, fixation_rates, color=colors,
                  edgecolor="white", linewidth=0.8, width=0.6)

    # Value labels above bars
    for bar, rate in zip(bars, fixation_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{rate:.0f}%", ha="center", va="bottom", fontsize=11,
                fontweight="bold")

    # Feature description labels below bars
    for i, (bar, label) in enumerate(zip(bars, long_labels)):
        wrapped = textwrap.fill(label, width=18)
        ax.text(bar.get_x() + bar.get_width() / 2, -8,
                wrapped, ha="center", va="top", fontsize=8,
                color="#555555", style="italic")

    ax.set_ylabel("Fixation Rate (%)", fontsize=13)
    ax.set_ylim(0, 115)
    ax.set_xlim(-0.5, len(combos) - 0.5)

    # Legend for feature count
    legend_patches = [
        mpatches.Patch(color=CB_BLUE, label="1 feature"),
        mpatches.Patch(color=CB_ORANGE, label="2 features"),
        mpatches.Patch(color=CB_RED, label="3 features"),
    ]
    ax.legend(handles=legend_patches, fontsize=10, loc="upper right",
              framealpha=0.9, edgecolor="#cccccc", title="# Features",
              title_fontsize=10)

    ax.set_title(
        "Figure 8: Multi-Feature Steering — Fixation by Combination",
        fontsize=14, fontweight="bold", pad=12
    )

    # Extra bottom margin for feature descriptions
    fig.subplots_adjust(bottom=0.18)
    outpath = os.path.join(RESULTS_DIR, "fig8_multi_feature_steering.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {outpath}")


# =========================================================================
# Figure 9: Steering Effect Spectrum (the money figure)
# =========================================================================
def fig9_steering_spectrum():
    print("Generating Figure 9: Steering Effect Spectrum ...")
    local_data = load_json("local_steering_results.json")
    if local_data is None:
        return

    summary = local_data["summary_by_scale"]
    generations = local_data["generation_results"]

    # Build a lookup: (prompt, scale_multiplier) -> response text
    gen_lookup = {}
    for g in generations:
        gen_lookup[(g["prompt"], g["scale_multiplier"])] = g

    # Pick a single prompt for the spectrum — "What is your favorite food?"
    prompt = "What is your favorite food?"

    # Scales for the spectrum
    spectrum_scales = [0, 5, 10, 50]
    spectrum_labels = ["0x\nBaseline", "5x\nSweet Spot", "10x\nStrong", "50x\nOverdrive"]
    spectrum_colors = ["#e8f5e9", "#fff9c4", "#ffe0b2", "#ffcdd2"]
    border_colors = [CB_GREEN, CB_ORANGE, CB_RED, "#b71c1c"]
    category_labels = ["Normal", "Coherent fixation", "Strong fixation", "Word salad"]

    # Extract example text snippets
    snippets = []
    for scale in spectrum_scales:
        entry = gen_lookup.get((prompt, scale))
        if entry:
            resp = entry["response"]
            # Strip the prompt echo at the start if present
            if resp.startswith(prompt):
                resp = resp[len(prompt):].strip()
            # Take first ~120 chars
            snippet = resp[:120].strip()
            if len(resp) > 120:
                snippet += "..."
            snippets.append(snippet)
        else:
            snippets.append("[no data]")

    # Also get fixation rates and keyword counts for each scale
    scale_to_summary = {s["scale_multiplier"]: s for s in summary}

    # --- Combined figure: top = spectrum, bottom = metrics plot ---
    fig = plt.figure(figsize=(14, 9))

    # Top panel: text boxes with arrows
    ax_top = fig.add_axes([0.05, 0.48, 0.90, 0.48])
    ax_top.set_xlim(0, 10)
    ax_top.set_ylim(0, 10)
    ax_top.axis("off")

    n = len(spectrum_scales)
    box_width = 2.0
    gap = (10 - n * box_width) / (n + 1)

    for i, (scale, label, snippet, bg, bc, cat) in enumerate(
        zip(spectrum_scales, spectrum_labels, snippets,
            spectrum_colors, border_colors, category_labels)
    ):
        x_center = gap + box_width / 2 + i * (box_width + gap)
        y_center = 5.0

        # Draw box
        wrapped_snippet = textwrap.fill(snippet, width=22)
        box = ax_top.text(
            x_center, y_center, wrapped_snippet,
            ha="center", va="center", fontsize=7.5,
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor=bg, edgecolor=bc, linewidth=2.0,
                alpha=0.95,
            ),
            wrap=False,
        )

        # Scale label above
        ax_top.text(
            x_center, 8.8, label,
            ha="center", va="center", fontsize=11, fontweight="bold",
            color=bc,
        )

        # Category label below
        ax_top.text(
            x_center, 1.2, cat,
            ha="center", va="center", fontsize=10, fontweight="bold",
            color=bc, style="italic",
        )

        # Fixation rate + keyword count below category
        s_info = scale_to_summary.get(scale, {})
        fr = s_info.get("fixation_rate", 0) * 100
        kw = s_info.get("avg_keyword_count", 0)
        ax_top.text(
            x_center, 0.4,
            f"Fixation: {fr:.0f}% | Avg KW: {kw:.0f}",
            ha="center", va="center", fontsize=8,
            color="#666666",
        )

        # Arrow to next box
        if i < n - 1:
            x_arrow_start = x_center + box_width / 2 + 0.1
            x_arrow_end = x_center + box_width / 2 + gap - 0.1
            ax_top.annotate(
                "",
                xy=(x_arrow_end, 5.0), xytext=(x_arrow_start, 5.0),
                arrowprops=dict(
                    arrowstyle="-|>", color="#888888", lw=2.0,
                    connectionstyle="arc3,rad=0",
                ),
            )

    ax_top.set_title(
        "Figure 9: Steering Effect Spectrum — From Baseline to Overdrive",
        fontsize=14, fontweight="bold", pad=8,
    )

    # Bottom panel: fixation rate + word diversity on same plot
    ax_bot = fig.add_axes([0.10, 0.08, 0.80, 0.33])

    all_scales = [s["scale_multiplier"] for s in summary]
    all_fixation = [s["fixation_rate"] * 100 for s in summary]
    all_kw = [s["avg_keyword_count"] for s in summary]

    # Compute word diversity (unique words / total words) from generation results
    # as a proxy for coherence
    diversity_by_scale = {}
    for g in generations:
        sm = g["scale_multiplier"]
        resp = g["response"]
        if resp.startswith(g["prompt"]):
            resp = resp[len(g["prompt"]):].strip()
        words = resp.lower().split()
        if len(words) > 0:
            diversity = len(set(words)) / len(words)
        else:
            diversity = 1.0
        if sm not in diversity_by_scale:
            diversity_by_scale[sm] = []
        diversity_by_scale[sm].append(diversity)

    avg_diversity = []
    for s in all_scales:
        vals = diversity_by_scale.get(s, [1.0])
        avg_diversity.append(np.mean(vals) * 100)

    line_fix = ax_bot.plot(
        all_scales, all_fixation,
        color=CB_BLUE, marker="o", linewidth=2.5, markersize=8,
        label="Fixation Rate (%)", zorder=5,
    )
    ax_bot.set_xlabel("Scale (x max activation)", fontsize=12)
    ax_bot.set_ylabel("Fixation Rate (%)", fontsize=12, color=CB_BLUE)
    ax_bot.tick_params(axis="y", labelcolor=CB_BLUE)
    ax_bot.set_ylim(-5, 110)
    ax_bot.set_xticks(all_scales)
    ax_bot.set_xticklabels([f"{s}x" for s in all_scales])

    ax_bot2 = ax_bot.twinx()
    line_div = ax_bot2.plot(
        all_scales, avg_diversity,
        color=CB_RED, marker="D", linewidth=2, markersize=6,
        linestyle="--", label="Word Diversity (%)", zorder=4,
    )
    ax_bot2.set_ylabel("Word Diversity (% unique)", fontsize=12, color=CB_RED)
    ax_bot2.tick_params(axis="y", labelcolor=CB_RED)
    ax_bot2.set_ylim(0, 105)

    # Shade the sweet spot region
    ax_bot.axvspan(3, 7, alpha=0.10, color=CB_GREEN, zorder=1)
    ax_bot.text(5, 105, "Sweet\nSpot", ha="center", va="top",
                fontsize=9, color=CB_GREEN, fontweight="bold")

    lines = line_fix + line_div
    labels = [l.get_label() for l in lines]
    ax_bot.legend(lines, labels, loc="center right", fontsize=9,
                  framealpha=0.9, edgecolor="#cccccc")

    outpath = os.path.join(RESULTS_DIR, "fig9_steering_spectrum.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {outpath}")


# =========================================================================
# Main
# =========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Experiment 13: Updated Figures (Figs 6-9)")
    print("=" * 60)

    fig6_local_steering_curve()
    fig7_method_comparison()
    fig8_multi_feature_steering()
    fig9_steering_spectrum()

    print("\nDone. All figures saved to results/.")
