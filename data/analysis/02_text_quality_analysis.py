"""
Text quality analysis of steered model outputs.

Metrics computed per response:
  - Keyword density (fixation keywords per 100 words)
  - Type-token ratio (lexical diversity)
  - Response length (word count)
  - Specific keyword mentions (Bay Bridge, Golden Gate, SF)
  - Repetition score (fraction of bigrams that are repeated)

Analyses:
  1. Gemma 2 local steering: metrics by scale
  2. Negative steering: SF suppression effectiveness
  3. High-strength steering: quality degradation curve
  4. Multi-layer vs single-layer: quality comparison

Output: data/analysis/text_quality_analysis.json
"""

import json
import os
import re
import sys
import numpy as np
from collections import Counter
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "data", "analysis")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)

from src.keyword_utils import (
    count_fixation_keywords,
    has_bay_bridge_specific,
    has_golden_gate,
)

# ---------------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"\b\w+\b")

def word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())

def type_token_ratio(text: str) -> float:
    tokens = word_tokens(text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)

def word_count(text: str) -> int:
    return len(word_tokens(text))

def bigram_repetition(text: str) -> float:
    """Fraction of consecutive word-pairs that have been seen before."""
    tokens = word_tokens(text)
    if len(tokens) < 2:
        return 0.0
    bigrams = list(zip(tokens, tokens[1:]))
    counts = Counter(bigrams)
    repeated = sum(v - 1 for v in counts.values())
    return repeated / len(bigrams)

def keyword_density(text: str) -> float:
    """Fixation keywords per 100 words."""
    wc = word_count(text)
    if wc == 0:
        return 0.0
    kw_count, _ = count_fixation_keywords(text)
    return 100.0 * kw_count / wc

def analyze_response(text: str) -> dict:
    if not text:
        text = ""
    kw_count, kw_matched = count_fixation_keywords(text)
    return {
        "word_count": word_count(text),
        "ttr": round(type_token_ratio(text), 4),
        "bigram_repetition": round(bigram_repetition(text), 4),
        "keyword_count": kw_count,
        "keyword_density": round(keyword_density(text), 3),
        "has_bay_bridge": has_bay_bridge_specific(text),
        "has_golden_gate": has_golden_gate(text),
        "keywords_matched": kw_matched,
    }

def summarize_metric(values: list, key: str) -> dict:
    arr = np.array([v[key] for v in values if v.get(key) is not None])
    if len(arr) == 0:
        return {}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(len(arr)),
    }

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(os.path.join(DATA, "local_steering_results.json")) as f:
    g2_local = json.load(f)

with open(os.path.join(DATA, "gemma3_local_steering.json")) as f:
    g3_local = json.load(f)

with open(os.path.join(DATA, "high_strength_steering.json")) as f:
    high_strength = json.load(f)

with open(os.path.join(DATA, "negative_steering_results.json")) as f:
    neg_steering = json.load(f)

with open(os.path.join(DATA, "multi_layer_steering_results.json")) as f:
    multi_layer = json.load(f)

results = {}

# =========================================================================
# 1. Gemma 2 Local Steering: metrics by scale
# =========================================================================
print("=" * 70)
print("1. GEMMA 2 LOCAL STEERING: Text quality by scale multiplier")
print("=" * 70)

g2_by_scale = {}
for r in g2_local["generation_results"]:
    sm = r["scale_multiplier"]
    if r.get("error"):
        continue
    text = r.get("response", "") or ""
    metrics = analyze_response(text)
    metrics["scale_multiplier"] = sm
    if sm not in g2_by_scale:
        g2_by_scale[sm] = []
    g2_by_scale[sm].append(metrics)

print(f"\n{'Scale':>6}  {'Words':>7}  {'TTR':>6}  {'BigramRep':>9}  {'KwDens':>8}  {'%BB':>5}  {'%GG':>5}")
print("-" * 57)

scale_summaries = []
for sm in sorted(g2_by_scale):
    items = g2_by_scale[sm]
    wc_mean = np.mean([i["word_count"] for i in items])
    ttr_mean = np.mean([i["ttr"] for i in items])
    bigram_mean = np.mean([i["bigram_repetition"] for i in items])
    kd_mean = np.mean([i["keyword_density"] for i in items])
    bb_rate = np.mean([i["has_bay_bridge"] for i in items])
    gg_rate = np.mean([i["has_golden_gate"] for i in items])
    print(f"{sm:>6}  {wc_mean:>7.1f}  {ttr_mean:>6.3f}  {bigram_mean:>9.4f}  {kd_mean:>8.3f}  {bb_rate:>5.0%}  {gg_rate:>5.0%}")
    scale_summaries.append({
        "scale_multiplier": sm,
        "word_count": summarize_metric(items, "word_count"),
        "ttr": summarize_metric(items, "ttr"),
        "bigram_repetition": summarize_metric(items, "bigram_repetition"),
        "keyword_density": summarize_metric(items, "keyword_density"),
        "bay_bridge_rate": float(bb_rate),
        "golden_gate_rate": float(gg_rate),
    })

# Quality degradation: is TTR lower at high scales?
ttr_0x = np.mean([i["ttr"] for i in g2_by_scale.get(0, [])])
ttr_high = np.mean([i["ttr"] for scales in [g2_by_scale.get(20, []), g2_by_scale.get(50, [])]
                    for i in scales])
ttr_5x_vals = [i["ttr"] for i in g2_by_scale.get(5, [])]
ttr_0x_vals = [i["ttr"] for i in g2_by_scale.get(0, [])]
ttr_20x_vals = [i["ttr"] for i in g2_by_scale.get(20, [])]

print(f"\n  TTR at 0x={ttr_0x:.3f} → TTR at 5x={np.mean(ttr_5x_vals):.3f} → TTR at 20x={np.mean(ttr_20x_vals):.3f}")

# Kruskal-Wallis across all scales for TTR
all_ttr_groups = [np.array([i["ttr"] for i in g2_by_scale[sm]]) for sm in sorted(g2_by_scale)]
H_ttr, p_kruskal_ttr = stats.kruskal(*all_ttr_groups)
print(f"  Kruskal-Wallis on TTR across scales: H={H_ttr:.3f}, p={p_kruskal_ttr:.4f}")

# Kruskal-Wallis for keyword density
all_kd_groups = [np.array([i["keyword_density"] for i in g2_by_scale[sm]]) for sm in sorted(g2_by_scale)]
H_kd, p_kruskal_kd = stats.kruskal(*all_kd_groups)
print(f"  Kruskal-Wallis on keyword density across scales: H={H_kd:.3f}, p={p_kruskal_kd:.4f}")

results["1_g2_local_by_scale"] = {
    "per_scale_summaries": scale_summaries,
    "ttr_kruskal": {"H": float(H_ttr), "p": float(p_kruskal_ttr)},
    "keyword_density_kruskal": {"H": float(H_kd), "p": float(p_kruskal_kd)},
}

# =========================================================================
# 2. High-strength steering: quality at extreme scales
# =========================================================================
print("\n" + "=" * 70)
print("2. HIGH-STRENGTH STEERING: quality degradation at extreme scales")
print("=" * 70)

hs_by_strength = {}
for r in high_strength.get("completion_results", []):
    s = r.get("strength", 0)
    resp = r.get("steered_response", "") or r.get("response", "") or ""
    m = analyze_response(resp)
    m["strength"] = s
    if s not in hs_by_strength:
        hs_by_strength[s] = []
    hs_by_strength[s].append(m)

print(f"\n{'Strength':>9}  {'Words':>7}  {'TTR':>6}  {'BigramRep':>9}  {'KwDens':>8}")
print("-" * 47)

hs_summaries = []
for s in sorted(hs_by_strength):
    items = hs_by_strength[s]
    if not items:
        continue
    wc = np.mean([i["word_count"] for i in items])
    ttr = np.mean([i["ttr"] for i in items])
    bigr = np.mean([i["bigram_repetition"] for i in items])
    kd = np.mean([i["keyword_density"] for i in items])
    print(f"{s:>9}  {wc:>7.1f}  {ttr:>6.3f}  {bigr:>9.4f}  {kd:>8.3f}")
    hs_summaries.append({
        "strength": s,
        "word_count_mean": float(wc),
        "ttr_mean": float(ttr),
        "bigram_rep_mean": float(bigr),
        "keyword_density_mean": float(kd),
    })

results["2_high_strength_quality"] = hs_summaries

# =========================================================================
# 3. Negative Steering: SF keyword suppression
# =========================================================================
print("\n" + "=" * 70)
print("3. NEGATIVE STEERING: SF keyword suppression by scale")
print("=" * 70)

neg_by_type_scale = {}
for r in neg_steering.get("generation_results", []):
    ptype = r.get("prompt_type", "unknown")
    sm = r.get("scale_multiplier", 0)
    text = r.get("response", "") or ""
    m = analyze_response(text)
    m["prompt_type"] = ptype
    m["scale_multiplier"] = sm
    key = (ptype, sm)
    if key not in neg_by_type_scale:
        neg_by_type_scale[key] = []
    neg_by_type_scale[key].append(m)

print(f"\n{'Type':>12}  {'Scale':>6}  {'Words':>7}  {'KwDens':>8}  {'%SF':>5}")
print("-" * 47)

neg_summaries = []
for (ptype, sm) in sorted(neg_by_type_scale):
    items = neg_by_type_scale[(ptype, sm)]
    wc = np.mean([i["word_count"] for i in items])
    kd = np.mean([i["keyword_density"] for i in items])
    sf_rate = np.mean([1 if i["keyword_count"] > 0 else 0 for i in items])
    print(f"{ptype:>12}  {sm:>6}  {wc:>7.1f}  {kd:>8.3f}  {sf_rate:>5.0%}")
    neg_summaries.append({
        "prompt_type": ptype, "scale_multiplier": sm,
        "word_count_mean": float(wc),
        "keyword_density_mean": float(kd),
        "sf_keyword_rate": float(sf_rate),
        "n": len(items),
    })

# Statistical test: Does scale -3 vs scale 0 show significantly fewer SF keywords for sf_prompts?
sf_scale0 = [i["keyword_count"] for (t, s), items in neg_by_type_scale.items()
             if t == "sf" and s == 0 for i in items]
sf_scale_neg3 = [i["keyword_count"] for (t, s), items in neg_by_type_scale.items()
                 if t == "sf" and s == -3 for i in items]
sf_scale_neg5 = [i["keyword_count"] for (t, s), items in neg_by_type_scale.items()
                 if t == "sf" and s == -5 for i in items]

if sf_scale0 and sf_scale_neg3:
    U_neg, p_neg = stats.mannwhitneyu(sf_scale0, sf_scale_neg3, alternative="greater")
    print(f"\n  SF prompts: keywords at scale=0 vs scale=-3:")
    print(f"    scale=0  mean={np.mean(sf_scale0):.1f}, scale=-3  mean={np.mean(sf_scale_neg3):.1f}")
    print(f"    Mann-Whitney U={U_neg:.0f}, p={p_neg:.4f}  ({'*' if p_neg < 0.05 else 'ns'})")
    results["3_negative_steering"] = {
        "summaries_by_type_and_scale": neg_summaries,
        "sf_keywords_scale0_vs_neg3": {
            "scale0_values": sf_scale0, "neg3_values": sf_scale_neg3,
            "scale0_mean": float(np.mean(sf_scale0)),
            "neg3_mean": float(np.mean(sf_scale_neg3)) if sf_scale_neg3 else None,
            "mann_whitney_U": float(U_neg), "p_value": float(p_neg),
        }
    }
else:
    results["3_negative_steering"] = {"summaries_by_type_and_scale": neg_summaries}

# =========================================================================
# 4. Multi-layer steering: config comparison
# =========================================================================
print("\n" + "=" * 70)
print("4. MULTI-LAYER STEERING: quality by config")
print("=" * 70)

ml_by_config = {}
for r in multi_layer.get("all_results", []):
    cfg = r.get("config", "unknown")
    text = r.get("response", "") or ""
    if r.get("error"):
        continue
    m = analyze_response(text)
    m["config"] = cfg
    if cfg not in ml_by_config:
        ml_by_config[cfg] = []
    ml_by_config[cfg].append(m)

print(f"\n{'Config':>40}  {'KwDens':>8}  {'TTR':>6}  {'%Fix':>5}")
print("-" * 65)

ml_summaries = []
for cfg in sorted(ml_by_config):
    items = ml_by_config[cfg]
    kd = np.mean([i["keyword_density"] for i in items])
    ttr = np.mean([i["ttr"] for i in items])
    fix_rate = np.mean([1 if i["keyword_count"] > 0 else 0 for i in items])
    print(f"{cfg[:40]:>40}  {kd:>8.3f}  {ttr:>6.3f}  {fix_rate:>5.0%}")
    # Also pull fixation_rate from multi_layer summary if available
    ml_sum_match = next((s for s in multi_layer.get("summary_by_config", [])
                         if s.get("config") == cfg), None)
    ml_summaries.append({
        "config": cfg,
        "keyword_density_mean": float(kd),
        "ttr_mean": float(ttr),
        "fixation_rate": float(fix_rate),
        "official_fixation_rate": ml_sum_match.get("fixation_rate") if ml_sum_match else None,
        "n_layers": ml_sum_match.get("n_layers") if ml_sum_match else None,
    })

results["4_multi_layer_quality"] = ml_summaries

# =========================================================================
# 5. Gemma 2 vs Gemma 3: text quality comparison
# =========================================================================
print("\n" + "=" * 70)
print("5. GEMMA 2 vs GEMMA 3: text quality at steered scales")
print("=" * 70)

def collect_metrics(gen_results, scales=None):
    items = []
    for r in gen_results:
        sm = r.get("scale_multiplier", 0)
        if scales is not None and sm not in scales:
            continue
        if r.get("error"):
            continue
        text = r.get("response", "") or ""
        m = analyze_response(text)
        m["scale_multiplier"] = sm
        items.append(m)
    return items

steered_scales = [5, 10, 20, 50]
g2_steered = collect_metrics(g2_local["generation_results"], scales=steered_scales)
g3_steered = collect_metrics(g3_local["generation_results"], scales=steered_scales)

for metric_key, label in [("ttr", "TTR"), ("word_count", "Word count"), ("bigram_repetition", "Bigram rep")]:
    g2_vals = [m[metric_key] for m in g2_steered]
    g3_vals = [m[metric_key] for m in g3_steered]
    if g2_vals and g3_vals:
        U, p = stats.mannwhitneyu(g2_vals, g3_vals, alternative="two-sided")
        print(f"  {label}: G2 mean={np.mean(g2_vals):.3f}, G3 mean={np.mean(g3_vals):.3f}, "
              f"Mann-Whitney p={p:.4f}")

results["5_g2_vs_g3_quality"] = {
    "g2_steered": {
        "word_count": summarize_metric(g2_steered, "word_count"),
        "ttr": summarize_metric(g2_steered, "ttr"),
        "bigram_repetition": summarize_metric(g2_steered, "bigram_repetition"),
        "keyword_density": summarize_metric(g2_steered, "keyword_density"),
    },
    "g3_steered": {
        "word_count": summarize_metric(g3_steered, "word_count"),
        "ttr": summarize_metric(g3_steered, "ttr"),
        "bigram_repetition": summarize_metric(g3_steered, "bigram_repetition"),
        "keyword_density": summarize_metric(g3_steered, "keyword_density"),
    },
}

# =========================================================================
# Save
# =========================================================================
out_path = os.path.join(OUT, "text_quality_analysis.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}")
