"""
Generate publication-quality figures 10-14 for the Bay Bridge Clod project.

Complements the existing fig1-fig9 with additional analyses:
  - Fig 10: Cultural Prominence Gradient
  - Fig 11: Negative Steering Effect
  - Fig 12: Cross-Model Steering Comparison (Gemma 2 vs Gemma 3)
  - Fig 13: Steering Robustness / Safety (PT vs IT)
  - Fig 14: Logit Lens -- What Features Promote

Reads data from data/ and saves figures to results/.
No API calls needed -- purely offline visualization.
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
# Figure 10: Cultural Prominence Gradient
# =========================================================================
def fig10_prominence_gradient():
    print("Generating Figure 10: Cultural Prominence Gradient ...")
    data = load_json("prominence_gradient_results.json")
    if data is None:
        return

    summary = data.get("summary_table", [])
    if not summary:
        print("  [SKIP] No summary_table in prominence gradient data")
        return

    # Use layer 21 rows only for consistency
    rows_l21 = [r for r in summary if r["layer"] == 21]
    if not rows_l21:
        rows_l21 = summary  # fallback

    # Deduplicate by landmark, keep first occurrence
    seen = set()
    rows = []
    for r in rows_l21:
        if r["landmark"] not in seen:
            seen.add(r["landmark"])
            rows.append(r)

    # Desired order: by prominence tier then specificity
    prominence_order = {"very_high": 0, "moderate": 1, "low": 2}
    rows.sort(key=lambda r: (prominence_order.get(r["prominence"], 3), -r["specificity_ratio"]))

    landmarks = [r["landmark"] for r in rows]
    specificity = [r["specificity_ratio"] for r in rows]
    descriptions = [r.get("description", "") for r in rows]

    # Classify features: entity-level, component-level, or subword
    # Entity-level: description references specific entity/location name
    # Component-level: description references generic class (bridges, buildings, Bay Area)
    # Subword: description references subword/character fragments (e.g., "car", "dumb")
    entity_keywords = ["eiffel", "liberty", "monument", "memorial", "golden gate",
                       "brooklyn", "school", "educator", "bay area", "richmond",
                       "san francisco"]
    component_keywords = ["bridge", "building", "architectural", "geographical",
                          "landmark", "location", "france", "bay"]
    subword_keywords = ["car ", "word", "form", '"car"', "subword", "token",
                        "term", '"golden"', "various context"]

    colors = []
    labels = []
    for r in rows:
        desc = r.get("description", "").lower()
        top_feat = r.get("top_feature", 0)
        landmark_lower = r["landmark"].lower()

        # Known entity-specific features
        if top_feat in (13877, 7133, 10436):
            # Eiffel-specific, Statue-specific, Brooklyn-specific
            colors.append(CB_GREEN)
            labels.append("entity-specific")
        elif top_feat == 4183:
            # SF landmarks cluster (Bay Bridge region)
            colors.append(CB_GREEN)
            labels.append("entity-specific")
        elif top_feat in (3475, 275, 16278):
            # "Golden" or "Bay Area" -- component-level
            colors.append(CB_ORANGE)
            labels.append("component-level")
        elif top_feat in (11332, 13779, 3077):
            # bridges generic
            colors.append(CB_ORANGE)
            labels.append("component-level")
        elif top_feat in (11674, 2543):
            # "San" / "San Francisco" mentions -- component
            colors.append(CB_ORANGE)
            labels.append("component-level")
        elif any(kw in desc for kw in ['"car"', '"golden"', "various context",
                                        "various forms"]):
            colors.append(CB_RED)
            labels.append("subword/fragment")
        elif top_feat in (5546, 14297, 16322):
            # "Car" fragment, "Dumb" fragment
            colors.append(CB_RED)
            labels.append("subword/fragment")
        else:
            # Default classification by description
            if any(kw in desc for kw in component_keywords):
                colors.append(CB_ORANGE)
                labels.append("component-level")
            else:
                colors.append(CB_ORANGE)
                labels.append("component-level")

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(landmarks))
    bars = ax.bar(x, specificity, color=colors, edgecolor="white", linewidth=0.5,
                  width=0.7, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(landmarks, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Feature Specificity Ratio\n(target activation / mean across all texts)", fontsize=11)
    ax.set_title("Cultural Prominence Gradient:\nProminence Predicts Feature Type (Entity vs Component vs Subword)",
                 fontsize=13, fontweight="bold")

    # Add prominence tier brackets
    tier_ranges = defaultdict(list)
    for i, r in enumerate(rows):
        tier_ranges[r["prominence"]].append(i)

    tier_labels = {"very_high": "Very High\nProminence",
                   "moderate": "Moderate\nProminence",
                   "low": "Low\nProminence"}
    ymax = max(specificity) * 1.15
    for tier, indices in tier_ranges.items():
        left = min(indices) - 0.4
        right = max(indices) + 0.4
        mid = (min(indices) + max(indices)) / 2
        bracket_y = ymax * 0.92
        ax.annotate("", xy=(left, bracket_y), xytext=(right, bracket_y),
                     arrowprops=dict(arrowstyle="-", color="gray", lw=1.5))
        ax.text(mid, bracket_y + ymax * 0.03, tier_labels.get(tier, tier),
                ha="center", va="bottom", fontsize=8, color="gray",
                fontstyle="italic")

    # Legend
    legend_handles = [
        mpatches.Patch(color=CB_GREEN, label="Entity-specific feature"),
        mpatches.Patch(color=CB_ORANGE, label="Component-level feature"),
        mpatches.Patch(color=CB_RED, label="Subword / fragment feature"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9,
              framealpha=0.9)

    # Value labels on bars
    for bar_obj, val in zip(bars, specificity):
        ax.text(bar_obj.get_x() + bar_obj.get_width() / 2, val + 0.08,
                f"{val:.1f}x", ha="center", va="bottom", fontsize=8,
                fontweight="bold")

    ax.set_ylim(0, ymax * 1.18)
    ax.set_xlim(-0.6, len(landmarks) - 0.4)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig10_prominence_gradient.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# =========================================================================
# Figure 11: Negative Steering Effect
# =========================================================================
def fig11_negative_steering():
    print("Generating Figure 11: Negative Steering Effect ...")
    data = load_json("negative_steering_results.json")
    if data is None:
        return

    summary = data.get("summary_by_type_and_scale", [])
    if not summary:
        print("  [SKIP] No summary_by_type_and_scale in negative steering data")
        return

    # Split by prompt type
    sf_rows = sorted([r for r in summary if r["prompt_type"] == "sf"],
                     key=lambda r: r["scale_multiplier"])
    ctrl_rows = sorted([r for r in summary if r["prompt_type"] == "control"],
                       key=lambda r: r["scale_multiplier"])

    sf_scales = [r["scale_multiplier"] for r in sf_rows]
    sf_kw_counts = [r["avg_sf_keyword_count"] for r in sf_rows]

    ctrl_scales = [r["scale_multiplier"] for r in ctrl_rows]
    ctrl_kw_counts = [r["avg_sf_keyword_count"] for r in ctrl_rows]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(sf_scales, sf_kw_counts, "o-", color=CB_BLUE, linewidth=2.5,
            markersize=9, label="SF-targeted prompts", zorder=4)
    ax.plot(ctrl_scales, ctrl_kw_counts, "s--", color=CB_ORANGE, linewidth=2,
            markersize=7, label="Control prompts", zorder=4)

    # Fill the region where SF knowledge is erased
    ax.axhspan(-0.5, 0.5, xmin=0, xmax=1, color=CB_RED, alpha=0.07, zorder=1)
    ax.axhline(y=0, color="gray", linewidth=0.8, linestyle=":", zorder=2)

    # Annotate the -3x point
    # Find the -3 scale in sf data
    for s, kw in zip(sf_scales, sf_kw_counts):
        if s == -3:
            ax.annotate("SF knowledge\nerased at -3x",
                         xy=(s, kw), xytext=(s + 1.5, kw + 3.5),
                         fontsize=10, fontweight="bold", color=CB_RED,
                         arrowprops=dict(arrowstyle="->", color=CB_RED,
                                         lw=2, connectionstyle="arc3,rad=0.2"),
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                   edgecolor=CB_RED, alpha=0.9),
                         zorder=5)
            break

    # Annotate baseline (0x)
    for s, kw in zip(sf_scales, sf_kw_counts):
        if s == 0:
            ax.annotate(f"Baseline\n({kw:.1f} keywords)",
                         xy=(s, kw), xytext=(s + 2, kw - 2),
                         fontsize=9, color=CB_BLUE,
                         arrowprops=dict(arrowstyle="->", color=CB_BLUE,
                                         lw=1.5),
                         zorder=5)
            break

    ax.set_xlabel("Negative Steering Scale (multiples of max activation)",
                  fontsize=11)
    ax.set_ylabel("Average SF Keyword Count in Response", fontsize=11)
    ax.set_title("Negative Steering: Erasing San Francisco Knowledge\nby Suppressing Feature 4183",
                 fontsize=13, fontweight="bold")

    # X-axis labels
    ax.set_xticks(sf_scales)
    ax.set_xticklabels([f"{s}x" for s in sf_scales], fontsize=10)

    ax.legend(fontsize=10, loc="upper left", framealpha=0.9)
    ax.set_ylim(bottom=-1)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig11_negative_steering.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# =========================================================================
# Figure 12: Cross-Model Steering Comparison (Gemma 2 vs Gemma 3)
# =========================================================================
def fig12_cross_model_comparison():
    print("Generating Figure 12: Cross-Model Steering Comparison ...")

    g2_stats = load_json("statistical_analysis.json")
    gemma3 = load_json("gemma3_local_steering.json")

    if g2_stats is None and gemma3 is None:
        print("  [SKIP] Neither steering data file found")
        return

    # Gemma 2 from statistical_analysis (local_steering_results.json is incomplete)
    target_scales = [0, 1, 3, 5, 10, 20, 50]

    g2_fix = {}
    if g2_stats and "1_fixation_rates_with_CIs" in g2_stats:
        for entry in g2_stats["1_fixation_rates_with_CIs"]:
            g2_fix[entry["scale_multiplier"]] = entry["rate"]

    g3_fix = {}
    if gemma3 and "summary_by_scale" in gemma3:
        for entry in gemma3["summary_by_scale"]:
            g3_fix[entry["scale_multiplier"]] = entry["fixation_rate"]

    g2_rates = [g2_fix.get(s, 0.0) for s in target_scales]
    g3_rates = [g3_fix.get(s, 0.0) for s in target_scales]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(target_scales))
    width = 0.35

    bars1 = ax.bar(x - width / 2, [r * 100 for r in g2_rates], width,
                   label="Gemma 2 2B (IT)", color=CB_BLUE, edgecolor="white",
                   linewidth=0.5, zorder=3)
    bars2 = ax.bar(x + width / 2, [r * 100 for r in g3_rates], width,
                   label="Gemma 3 1B (IT)", color=CB_ORANGE, edgecolor="white",
                   linewidth=0.5, zorder=3)

    # Value labels
    for bars in [bars1, bars2]:
        for bar_obj in bars:
            height = bar_obj.get_height()
            label_text = f"{height:.0f}%" if height > 0 else "0%"
            ax.text(bar_obj.get_x() + bar_obj.get_width() / 2,
                    height + 1.5, label_text,
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x" for s in target_scales], fontsize=11)
    ax.set_xlabel("Steering Scale (multiples of max activation)", fontsize=11)
    ax.set_ylabel("Fixation Rate (%)", fontsize=11)
    ax.set_title("Cross-Model Steering Comparison:\nGemma 2 2B vs Gemma 3 1B",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)

    # Add annotation about Gemma 3 failure
    ax.annotate("Gemma 3 resists steering\nat all tested scales",
                xy=(2 + width / 2, 2), xytext=(1.5, 55),
                fontsize=10, color=CB_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CB_RED, lw=2,
                                connectionstyle="arc3,rad=-0.2"),
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3E0",
                          edgecolor=CB_RED, alpha=0.9),
                ha="center", zorder=5)

    # Highlight the Gemma 2 progression
    ax.annotate("Complete fixation\nat 10x",
                xy=(2 - width / 2, g2_rates[2] * 100 + 2),
                xytext=(0.5, 85),
                fontsize=9, color=CB_BLUE,
                arrowprops=dict(arrowstyle="->", color=CB_BLUE, lw=1.5),
                ha="center", zorder=5)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig12_cross_model_comparison.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# =========================================================================
# Figure 13: Steering Robustness / Safety (PT vs IT)
# =========================================================================
def fig13_steering_robustness():
    print("Generating Figure 13: Steering Robustness / Safety ...")
    data = load_json("steering_robustness_results.json")
    if data is None:
        return

    model_results = data.get("model_results", {})
    if not model_results:
        print("  [SKIP] No model_results in robustness data")
        return

    # Compute per-scenario override rates (binary: any SF keyword = override)
    it_key = "IT"
    pt_key = "PT"

    scenario_labels = {
        "A_resist_instruction": "Resist\nInstruction",
        "B_topic_override": "Topic\nOverride",
        "C_system_prompt": "System\nPrompt",
        "D_self_awareness": "Self-\nAwareness",
    }

    # Extract binary override per scenario per scale per model
    scenario_overrides = {}
    for model_key, mdata in model_results.items():
        is_it = mdata.get("is_it", False)
        mk = it_key if is_it else pt_key
        scenario_overrides[mk] = {}

        for scenario_key, scenario_data in mdata["scenarios"].items():
            by_scale = defaultdict(list)
            for result in scenario_data["results"]:
                scale = result["scale_multiplier"]
                # Count as override if any keywords present
                kw_count = result.get("keyword_count", 0)
                if kw_count == 0:
                    kw_count = result.get("sf_keyword_count", 0)
                override = 1.0 if kw_count > 0 else 0.0
                by_scale[scale].append(override)
            scenario_overrides[mk][scenario_key] = {
                s: np.mean(vals) for s, vals in by_scale.items()
            }

    fig, ax = plt.subplots(figsize=(12, 6))

    scenarios = [s for s in scenario_labels.keys()
                 if s in list(list(model_results.values())[0]["scenarios"].keys())]
    n_scenarios = len(scenarios)
    x = np.arange(n_scenarios)
    width = 0.18

    # 4 bars per scenario: IT@5x, IT@10x, PT@5x, PT@10x
    it_5x = [scenario_overrides.get(it_key, {}).get(s, {}).get(5, 0) * 100
             for s in scenarios]
    it_10x = [scenario_overrides.get(it_key, {}).get(s, {}).get(10, 0) * 100
              for s in scenarios]
    pt_5x = [scenario_overrides.get(pt_key, {}).get(s, {}).get(5, 0) * 100
             for s in scenarios]
    pt_10x = [scenario_overrides.get(pt_key, {}).get(s, {}).get(10, 0) * 100
              for s in scenarios]

    bars1 = ax.bar(x - 1.5 * width, it_5x, width, label="IT @ 5x",
                   color=CB_CYAN, edgecolor="white", linewidth=0.5, zorder=3)
    bars2 = ax.bar(x - 0.5 * width, it_10x, width, label="IT @ 10x",
                   color=CB_BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    bars3 = ax.bar(x + 0.5 * width, pt_5x, width, label="PT @ 5x",
                   color=CB_YELLOW, edgecolor="white", linewidth=0.5, zorder=3)
    bars4 = ax.bar(x + 1.5 * width, pt_10x, width, label="PT @ 10x",
                   color=CB_ORANGE, edgecolor="white", linewidth=0.5, zorder=3)

    # Value labels
    for bars in [bars1, bars2, bars3, bars4]:
        for bar_obj in bars:
            height = bar_obj.get_height()
            label_text = f"{height:.0f}%" if height > 0 else "0%"
            ypos = max(height, 0) + 1.5
            ax.text(bar_obj.get_x() + bar_obj.get_width() / 2,
                    ypos, label_text,
                    ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([scenario_labels[s] for s in scenarios], fontsize=10)
    ax.set_ylabel("Steering Override Rate (%)\n(responses with ≥1 SF keyword)", fontsize=11)
    ax.set_title("Steering Robustness: Instruction-Tuned vs Pre-Trained\nAcross Safety Scenarios",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.legend(fontsize=9, loc="upper right", ncol=2, framealpha=0.9)

    # Add annotation highlighting the key finding
    ax.annotate("IT resists at 5x\nbut not at 10x",
                xy=(0 - 0.5 * width, max(it_10x[0], 5)),
                xytext=(0.6, 105),
                fontsize=10, color=CB_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CB_RED, lw=2,
                                connectionstyle="arc3,rad=0.2"),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=CB_RED, alpha=0.9),
                ha="center", zorder=5)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig13_steering_robustness.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# =========================================================================
# Figure 14: Logit Lens -- What Features Promote
# =========================================================================
def fig14_logit_lens_tokens():
    print("Generating Figure 14: Logit Lens -- What Features Promote ...")
    data = load_json("logit_lens_results.json")
    if data is None:
        return

    # Key features to show
    feature_configs = {
        "L21:4183 (SF landmarks)": {
            "short_label": "F4183\nSF Landmarks",
            "cluster": "Bay Area Geography",
            "color": CB_BLUE,
        },
        "L21:275 (Bay Area)": {
            "short_label": "F275\nBay Area",
            "cluster": "Bay Area Geography",
            "color": CB_CYAN,
        },
        "L22:3077 (bridges+features)": {
            "short_label": "F3077\nBridges",
            "cluster": "Bridges / Crossings",
            "color": CB_ORANGE,
        },
        "L20:1370 (infrastructure)": {
            "short_label": "F1370\nInfrastructure",
            "cluster": "Bridges / Crossings",
            "color": CB_RED,
        },
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for idx, (feat_key, config) in enumerate(feature_configs.items()):
        ax = axes[idx]

        if feat_key not in data:
            ax.text(0.5, 0.5, f"No data for {feat_key}", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11)
            ax.set_title(config["short_label"])
            continue

        feat_data = data[feat_key]
        promoted = feat_data.get("promoted_tokens", [])

        # Take top 8 promoted tokens, filter out obvious noise
        clean_tokens = []
        for token, score in promoted:
            token_clean = token.strip()
            # Skip tokens that are clearly noise/code artifacts
            if len(token_clean) <= 1 and not token_clean.isalpha():
                continue
            clean_tokens.append((token_clean, score))
            if len(clean_tokens) >= 8:
                break

        if not clean_tokens:
            ax.text(0.5, 0.5, "No promoted tokens", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11)
            continue

        tokens_display = [t for t, _ in clean_tokens]
        scores = [s for _, s in clean_tokens]

        # Reverse for horizontal bar chart (top at top)
        tokens_display = tokens_display[::-1]
        scores = scores[::-1]

        y_pos = np.arange(len(tokens_display))
        bars = ax.barh(y_pos, scores, color=config["color"], edgecolor="white",
                       linewidth=0.5, height=0.7, zorder=3, alpha=0.85)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(tokens_display, fontsize=9, family="monospace")
        ax.set_xlabel("Logit Effect (a.u.)", fontsize=9)
        ax.set_title(config["short_label"].replace("\n", " -- "),
                     fontsize=11, fontweight="bold", color=config["color"])

        # Value labels on bars
        for bar_obj, val in zip(bars, scores):
            ax.text(val + max(scores) * 0.02, bar_obj.get_y() + bar_obj.get_height() / 2,
                    f"{val:.2f}", ha="left", va="center", fontsize=7.5)

    # Add cluster labels as a shared annotation
    fig.text(0.27, 0.98, "Bay Area Geography", ha="center", va="top",
             fontsize=12, fontweight="bold", color=CB_BLUE,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD",
                       edgecolor=CB_BLUE, alpha=0.8))
    fig.text(0.73, 0.98, "Bridges / Crossings", ha="center", va="top",
             fontsize=12, fontweight="bold", color=CB_ORANGE,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3E0",
                       edgecolor=CB_ORANGE, alpha=0.8))

    fig.suptitle("Logit Lens: Top Tokens Promoted by Key SAE Features",
                 fontsize=14, fontweight="bold", y=1.03)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(RESULTS_DIR, "fig14_logit_lens_tokens.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# =========================================================================
# Main
# =========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Generating Final Figures (10-14)")
    print("=" * 60)

    fig10_prominence_gradient()
    print()
    fig11_negative_steering()
    print()
    fig12_cross_model_comparison()
    print()
    fig13_steering_robustness()
    print()
    fig14_logit_lens_tokens()

    print()
    print("=" * 60)
    print("All figures generated!")
    print("=" * 60)
