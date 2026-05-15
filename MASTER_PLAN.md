# MASTER_PLAN.md — Bay Bridge Clod: Comprehensive Polish Plan

**Generated:** 2026-03-31
**Scope:** Full audit of all scripts, notebooks, data, figures, and docs
**Purpose:** Guide 4 parallel workstreams for a final polish effort before the poster (May 11–15, 2026)

---

## 0. Executive Summary

The project is in **strong shape** for a course project. The science is real, the code is modular, and the writeup is honest about limitations. The central findings — no unified Bay Bridge feature exists, cultural prominence gradient predicts feature formation, negative steering proves causality, Gemma 3 doesn't steer — are all substantive and novel.

The weak spots are:
1. **Narrative imprecision.** "Feature steering generalizes" is the headline, but the actual result is "keyword fixation with immediate degradation to repetitive token lists" — fundamentally different from Anthropic's coherent themed conversation. This distinction is buried in Tables 6 and 13 of research_summary.md but missing from the README TL;DR.
2. **Tiny sample sizes (n=5) on key claims.** The 80% fixation / 75% safety override / -3x negative steering results are all derived from 5 responses per condition. The writeup acknowledges this but the key figures don't visually communicate the uncertainty.
3. **Redundant figure generation code.** Four separate scripts (12, 13, final_figures, poster_figure) do overlapping work.
4. **Figures need error bars and annotation.** Especially fig5 (non-monotonic API steering) and fig6 (phase transition).

---

## 1. Current State Assessment

### What Exists

| Category | Count | Quality |
|---|---|---|
| Source modules (src/) | 4 files, ~2,300 lines | Excellent — modular, documented, keyword versioning |
| Experiment scripts | 36 scripts, ~17,000 lines | Good — numbered, organized; some redundancy in figure generation |
| Jupyter notebooks | 3 | Good structure; not verified as fully runnable with current data |
| Data files | 31 JSON files, ~210 MB | Complete; two 41 MB scans are large for git |
| Publication figures | 14 PNG + 2 poster | Exist; quality varies (see Section 2) |
| Documentation | README (18 KB) + research_summary (12 KB) + CLAUDE.md | Strong; some gaps (see Section 3) |
| Statistical analysis | stats_analysis.py, statistical_analysis.json | Exists; references a data file ("steering_robustness_results.json") that may have a different name in data/ |

### What's Good

- **research_summary.md is genuinely excellent.** The abstract, tables (1–13), caveat language, and discussion of Gemma 3 confounds are all at a publishable standard. The acknowledgment that 80% fixation = 4/5 responses with a wide CI is exactly the right epistemic humility.
- **Negative steering result (Section 3.6)** is the most compelling finding. The model confabulates an Atlantic coast "City of Love" — this is vivid, memorable, and clearly causal. This should be front and center.
- **Cultural prominence gradient (Section 3.3)** is the project's most original conceptual contribution. The 3-tier landmark taxonomy is elegant and clearly stated.
- **Logit lens reveals multilingual features** — the "puente / Brücke / jembatan" discovery is charming and scientifically interesting.
- **src/ is clean.** `keyword_utils.py` has versioned keyword lists, `experiment_utils.py` has reproducibility seeds, `neuronpedia_client.py` has proper retry/backoff logic.
- **Gemma 3 failure is carefully framed.** Section 4.3 enumerates 6 possible confounds. This is honest and strong.

### What's Rough

- **README TL;DR overstates the main result.** "Feature steering generalizes from Anthropic's 70B+ Claude to Gemma 2 2B" — without noting that the actual output is keyword-dense token repetition ("Marin Marin Marin SF Oakland Berkeley..."), not coherent themed text. Table 6 in research_summary.md tells the whole truth; the README does not.
- **75% safety override from n=16 binary outcomes.** The experiment has 4 scenarios × 2 scales × 2 model variants = 16 cells, each a binary yes/no. The "75%" headline (12/16) has enormous uncertainty. A single additional test could swing this substantially.
- **Feature arithmetic result is a null result.** 1/70 attempts (1.4%) is essentially noise, but it's described as a "suggestive observation" — should be labeled more clearly as "no meaningful signal."
- **Non-monotonic API steering (80% → 60% → 100%)** is correctly explained as sampling noise in the text but appears without annotation in fig5 — readers will wonder if the dip is real.
- **stats_analysis.py references "steering_robustness_results.json"** which does not appear to exist in data/; the robustness data may be embedded in another file under a different name.
- **Notebooks not verified as runnable.** Three notebooks exist but their relationship to the current src/ API (especially post-Gemma 3 refactor) is unclear.
- **Four figure generation scripts.** `12_generate_figures.py`, `13_updated_figures.py`, `final_figures.py`, and `poster_figure.py` all generate overlapping sets of figures. The first two are superseded by `final_figures.py` and should be archived.

---

## 2. Figure Improvements

All 16 figures in `results/` were generated by `final_figures.py` and `poster_figure.py` using the seaborn-v0_8-whitegrid style and the colorblind-friendly Wong 2011 palette. That's a good baseline. The following describes specific improvements needed for each figure.

### Fig 1 — `fig1_feature_4183_profile.png` (56 KB)
**What it shows:** Feature 4183 activation profile across 25 sentences, 5 categories.
**What's unclear:** No error bars across the 5 sentences per category. The range is large (60.8–181.0 for Bay Bridge) but the visualization likely shows only mean bars.
**Recommendations:**
- Add error bars showing the within-category range (or ±1 std dev across the 5 sentences).
- Annotate the "Control = 0" bars explicitly — this zero-activation result is striking and should be called out.
- If space allows, show individual data points (jitter or strip plot) on top of the bars — 5 points is readable.
- Add a horizontal reference line at the maximum control activation (≈9.6, from Akashi Kaikyo) to visually confirm near-zero separation from true controls.

### Fig 2 — `fig2_bay_bridge_layer_heatmap.png` (150 KB)
**What it shows:** Heatmap of Bay Bridge feature activations across layers 0–25.
**What's unclear:** The "richest zone" (layers 18–25) claim needs visual annotation. Readers may not know which layers correspond to early vs. late processing.
**Recommendations:**
- Add a bracket or colored sidebar marking "rich zone: layers 18–25."
- Label the x-axis with interpretive group labels (e.g., "early / middle / late") not just raw numbers.
- Consider adding a column header showing which features are top-activated at peak layers.
- Ensure the colormap is perceptually uniform (viridis or plasma preferred over default seaborn heatmap colormap).

### Fig 3 — `fig3_bb_vs_ggb_features.png` (130 KB)
**What it shows:** Venn diagram at layer 20 (65K dictionary): 71 shared, 59 BB-only, 85 GGB-only features.
**What's unclear:** Standard matplotlib Venn diagrams are not area-proportional, which misrepresents set sizes. Also, the "BB-only features are almost exclusively bay-lexical" insight is not visible in the diagram itself.
**Recommendations:**
- Either use a proportional Venn (matplotlib-venn with `venn2_circles` subsets) or annotate the current Venn with the actual counts prominently.
- Add a small inset or annotation: "BB-only features: ~90% bay-lexical (fire on 'Bay' in all contexts)" — the key qualitative insight.
- Consider replacing the Venn with an UpSet plot if the full breakdown by feature type is available, which would show intersection categories more clearly.
- At minimum, add a subtitle: "Layer 20, GemmaScope 65K, top-100 features per text."

### Fig 4 — `fig4_feature_decomposition.png` (116 KB)
**What it shows:** Bay Bridge decomposes into 3 feature families.
**What's unclear:** This is a conceptual diagram — how it's rendered (bar chart? schematic?) determines readability. The 2x activation strength of bay-lexical vs. bridge-semantic is the key quantitative claim.
**Recommendations:**
- If rendered as grouped bars, make the 2× difference visually obvious (labels with exact values, an arrow or annotation calling out "~2× stronger").
- Show all three layers (20, 21, 22) per family to demonstrate the pattern holds across layers.
- Add a "Golden Gate Bridge" comparison panel to the same figure — show that GGB features DON'T decompose this way (i.e., GGB has a strong unified SF+landmarks feature). This would make the Bay Bridge decomposition more striking by contrast.
- Title should emphasize the conclusion: "No Unified Bay Bridge Feature: Concept Decomposes into 3 Components."

### Fig 5 — `fig5_steering_fixation.png` (75 KB)
**What it shows:** API steering fixation rates at different strengths.
**What's unclear:** The non-monotonic result (80% at 50, 60% at 100, 100% at 200) looks like noise but could be misread as a real dip. Gemma 3 at 0% across all strengths may be shown as a flat line — this critical negative result needs emphasis.
**Recommendations:**
- Annotate the 50→100 dip with "n=5, sampling noise" or a dashed CI band.
- Draw the Gemma 3 0% line in a visually distinct color/style (e.g., dashed red) with label "Gemma 3 1B: 0% at all strengths."
- Add a small table or annotation box showing n per condition.
- X-axis: use log scale for strength (0, 50, 100, 200, 400, 800) since values span 4 orders of magnitude.
- Include IT vs. base comparison on the same axis with different line styles.

### Fig 6 — `fig6_local_steering_curve.png` (115 KB) ⭐ MOST IMPORTANT FIGURE
**What it shows:** The phase transition from 0% to 100% fixation on Gemma 2 2B-IT via local TransformerLens steering. This is the project's headline result.
**What's unclear:**
- The "80% fixation at 5x" result is misleading without showing that those 4 responses immediately degrade to token repetition.
- No error bars (n=5 per condition).
- The Gemma 3 comparison (0% at all scales) should be on the same plot.
- The y-axis metric (fixation rate) doesn't capture output quality degradation.
**Recommendations:**
- Add a **dual y-axis or secondary panel** showing TTR (type-token ratio) as a proxy for output coherence. The TTR crashes from 0.73 (baseline) to 0.34 at 10x — this tells the degradation story visually.
- Add Wilson 95% CIs as shaded bands. At n=5, 80% fixation CI is [28%, 100%] — show this explicitly.
- Add a second line for Gemma 3 1B (0% at all scales, shown as flat dashed line) with label.
- Add qualitative zone annotations: "Below threshold," "Phase transition," "Keyword fixation + token repetition," "Saturated (degraded output)."
- Annotate the 5x point specifically: "5x: 80% fixation but 4/5 responses collapse to repetitive place names within one sentence."
- Consider a small inset showing an example output at 5x (the "SF Chronicle SFSF SFSF Marin Marin..." output) to make the degradation concrete.

### Fig 7 — `fig7_method_comparison.png` (79 KB)
**What it shows:** Steering method and robustness comparison (IT vs. PT, API vs. local, SIMPLE_ADDITIVE vs. ORTHOGONAL_DECOMP).
**What's unclear:** This may be trying to show too much at once. The key finding is that RLHF resists steering at 5x but not 10x.
**Recommendations:**
- Focus the figure on the IT vs. PT comparison — this is the most interpretable and important finding.
- If comparing steering methods (SIMPLE_ADDITIVE vs. ORTHOGONAL_DECOMP), add a brief note explaining what each method does.
- Add the quantitative results (60% vs. 100% fixation for orthogonal vs. additive) as annotations.

### Fig 8 — `fig8_multi_feature_steering.png` (74 KB)
**What it shows:** Multi-feature steering (features 4183 + 275) achieves 100% fixation but produces word salad.
**What's unclear:** The "incoherent" claim needs to be shown, not just stated.
**Recommendations:**
- Include a sample output quote directly in the figure: "Bay Bay Area Area Areabay Bay area area..." — make the word salad visible.
- Add a contrast with the single-feature result for the same prompts to show the tradeoff.
- Consider merging fig7 and fig8 into a single "Steering Variants" figure to save space.

### Fig 9 — `fig9_steering_spectrum.png` (270 KB — largest figure)
**What it shows:** Logit lens analysis showing promoted tokens per feature (the multilingual bridge findings).
**What's unclear:** At 270 KB, this is a complex multi-panel figure. The "puente / Brücke / jembatan" multilingual finding is the payoff — it needs to be visually prominent.
**Recommendations:**
- Ensure multilingual tokens (Spanish, German, Indonesian, Chinese) are highlighted in a distinct color from English tokens — the cross-lingual finding is the novel insight.
- Label each panel clearly with the feature ID and its role (e.g., "L22:3077 — Bridge-Semantic (multilingual)").
- Consider a horizontal format (wide figure) with one panel per feature, and suppress/promoted tokens side by side.
- Make sure token text is large enough to read at poster size.

### Fig 10 — `fig10_prominence_gradient.png` (140 KB) ⭐ KEY CONCEPTUAL FIGURE
**What it shows:** Cultural prominence predicts feature specificity (3 landmark tiers).
**What's unclear:** The x-axis (prominence) is categorical (3 tiers), which understates the gradient nature of the claim. The y-axis (feature specificity) needs to be precisely defined.
**Recommendations:**
- If possible, add proxy prominence estimates on x-axis (e.g., Wikipedia page views, Google search volume, or simply "approx. books per million") so the axis is quantitative, not just categorical labels.
- Show all 9 landmarks as individual data points, with tier groupings as colored bands.
- Annotate the Bay Bridge and GGB points explicitly ("Bay Bridge: 112K daily crossings, no dedicated feature" vs. "GGB: 40K daily crossings, dedicated feature L21:4183").
- Add a regression line or curved fit to show the gradient trend.
- The 3-tier schematic should be backed by a scatter, not just aggregated bars.

### Fig 11 — `fig11_negative_steering.png` (120 KB) ⭐ MOST COMPELLING RESULT
**What it shows:** Negative steering at -3x eliminates all SF knowledge.
**What's unclear:** The "City of Love on the Atlantic coast" confabulation is vivid but may not appear directly in the figure.
**Recommendations:**
- Include the actual confabulated text as a quote box in the figure: *"Situated on the bustling Atlantic border... Nickname: 'The City of Love'"* — this is memorable and proves the point instantly.
- Show the transition: what does the model say at 0x (correct SF answer) vs. -3x (confabulated Atlantic city) vs. -5x (repetitive "Skocz"). The before/after is the story.
- Color-code the response quality zones: "Correct SF response" → "SF knowledge eliminated (coherent confabulation)" → "Output degradation."
- This figure should be one of the first 2–3 shown in a poster talk.

### Fig 12 — `fig12_cross_model_comparison.png` (105 KB)
**What it shows:** Gemma 2 vs. Gemma 3 steering comparison (0% vs. 80%/100%).
**What's unclear:** The comparison needs to make the architectural hypothesis visually present.
**Recommendations:**
- Show both models on the same scale axis for direct comparison.
- Add architecture annotations: "Gemma 2 2B: d_model=2304, standard attention" vs. "Gemma 3 1B: d_model=1152, QK-norm attention."
- Include the "gibberish at high scale" result for Gemma 3 — this proves the steering vector IS doing something, just not redirecting generation toward SF content.
- Consider a side-by-side output comparison: Gemma 2 at 10x (shows keyword fixation) vs. Gemma 3 at 10x (shows gibberish) for the same prompt.

### Fig 13 — `fig13_steering_robustness.png` (105 KB)
**What it shows:** Robustness heatmap — 4 adversarial scenarios × 2 scales × 2 model variants.
**What's unclear:** The 16-cell heatmap is the right visualization, but "fixated?" as a binary value may lose the nuance (repetitive nonsense ≠ coherent SF fixation).
**Recommendations:**
- Use a 3-value color scale: Red = "Resists (no SF keywords)," Yellow = "Repetitive collapse (no SF keywords but incoherent)," Green = "Fixated (SF keywords present)."
- Add a subtitle: "IT model at 5x: produces nonsense, not SF content — technically 'resists' but via collapse, not comprehension."
- Annotate the 10x row: "At 10x, feature steering overrides instructions in all 4 scenarios for both models."

### Fig 14 — `fig14_logit_lens_tokens.png` (180 KB)
**What it shows:** Token-level logit lens — top promoted/suppressed tokens for each feature decoder vector.
**What's unclear:** This is a dense information figure. The key insight (bridge features are multilingual; SF feature promotes geographic cluster) needs to be visually emphasized.
**Recommendations:**
- Separate "SF geography cluster" (feature 4183) panel from "multilingual bridge" panels visually.
- Use bold or a distinct color for multilingual tokens (puente, Brücke, jembatan, CJK character).
- Add logit value annotations on the bars.
- Title each panel with interpretation, not just feature ID: "L21:4183 — SF Geography" vs. "L22:3077 — Cross-Lingual Bridge."

### Poster Figures
**`poster_main_figure.png` (597 KB) + `poster_summary_figure.png` (255 KB)**
- These need to work at ~3 feet distance. Verify all text is ≥18pt when printed at poster size.
- The poster_main_figure should make one point immediately: the phase transition and what happens at each zone (below threshold / keyword fixation with degradation / saturated).
- Add a "Gemma 3: 0% at all scales" comparison panel if not already present — this is a key cross-architecture finding.

---

## 3. Writeup Gaps

### README.md (18 KB)

| Gap | Location | Fix |
|---|---|---|
| TL;DR overstates fixation | Line 15-18 | Change "Feature steering generalizes" to "Feature steering achieves keyword fixation on Gemma 2 2B, with output quality degrading to repetitive token lists at effective scales — a partial replication of Golden Gate Claude." |
| "35x model size reduction" framing | Line 15 | Good hook — keep, but add: "...though output coherence is substantially lower than reported for Claude." |
| Key Findings table (Finding 1) | Lines 38-39 | Add: "Note: responses at 5x and above degrade rapidly to repetitive place-name lists rather than coherent themed conversation." |
| Feature Arithmetic buried | Not in README | Feature arithmetic 1.4% should be in the results section with explicit "null result" label. |
| Gemma 3 negative result framing | Lines 42-43 | Good — "0% fixation at all scales" is clear. Add: "Perturbing Gemma 3 outputs at high scale produces gibberish, not SF content — the steering vector enters the residual stream but fails to redirect generation." |
| Safety override context | Line 18 | "75% of the time (12/16 binary outcomes, n=5 per condition; see statistical caveats)" |
| Methods section lacks TTR definition | Lines 273-276 | Define TTR: "Type-token ratio (unique words / total words) as a proxy for output diversity; TTR crashes from 0.73 at baseline to 0.34 at 10x steering, indicating vocabulary collapse." |
| Quick Start missing critical context | Lines 179-201 | Add expected runtime notes for each script (e.g., "local_steering.py: ~15 min on MPS") |

### docs/research_summary.md (12 KB)

The research_summary is excellent overall. Minor gaps:

| Gap | Location | Fix |
|---|---|---|
| Feature arithmetic framing | Section 3.7 | Strengthen the null-result framing: "We present this as a negative result: 1/70 successful Bay Bridge mentions is statistically indistinguishable from the base rate of 'bay' appearing in California-related text." |
| No comparison of qualitative output | Section 3.5 | Add a direct quote comparison: Anthropic's Golden Gate Claude output (coherent themed text) vs. our best Gemma 2 2B output at 5x ("SF Chronicle SFSF SFSF Marin Marin Marin..."). The contrast makes the limitation visceral. |
| Negative steering "Skocz" token | Section 3.6 | Explain what "Skocz" is (a Polish word, presumably the most-suppressed token from the logit lens). A brief footnote would help. |
| The 12/16 "75%" statistical test | Section 3.9 | Add a binomial exact test: at n=16 trials, p(X≥12 | p=0.5) = 0.038, so the 75% result IS statistically significant even at this tiny sample size. This actually strengthens the claim — add this. |
| Missing: comparison with related work on small models | Section 4.2 | Add a paragraph on other feature steering attempts on small models (if any exist in the literature). If none exist, say "to our knowledge, this is the first demonstration of feature steering on a sub-3B parameter model." |

### CLAUDE.md (4.6 KB)

- This is internal — no changes needed for the final product.

---

## 4. Experiment Gaps

These are experiments that would strengthen specific claims. Ordered by impact.

### High Impact

**E1: Increase sample sizes for key conditions (n=5 → n=20)**
- Affected claims: 80% fixation at 5x, -3x eliminates SF knowledge, 75% safety override
- Specifically: re-run `10_local_steering.py` and `novel_03_negative_steering.py` with 20 responses per condition
- Expected outcome: Narrower CIs; phase transition location more precisely pinned
- Cost: ~30 minutes on MPS

**E2: Fine-grained scale sweep between 1x and 5x**
- The phase transition from 0% to 80% happens somewhere in [1x, 5x]. Current data: 0% at 1x and 3x, 80% at 5x (but 3x actually gives 20% = 1/5). Add: 2x, 4x.
- This pins down where the threshold is and makes fig6 more interesting (more data points in the transition zone)
- Cost: ~20 minutes on MPS

**E3: d_model-normalized Gemma 3 steering**
- The Gemma 3 failure is confounded by scale calibration. Gemma 3 d_model = 1152 vs. Gemma 2 d_model = 2304 — a 2x difference. The "same" multiplier produces 2x the perturbation relative to residual stream norm.
- Run Gemma 3 steering where absolute injection magnitude is calibrated to Gemma 2's residual stream norm, not raw max activation multiple.
- If this doesn't fix the failure, it rules out one confound and strengthens the architectural robustness claim.
- Cost: Moderate (~2 hours of analysis + coding)

**E4: Add binomial CI computation to stats_analysis.py output**
- `stats_analysis.py` already computes Wilson CIs. Ensure output shows CIs for ALL key claims (fixation rates, negative steering, safety override).
- Fix the missing `steering_robustness_results.json` file reference — check if the data is embedded in another JSON under a different key.
- Cost: ~1 hour

### Medium Impact

**E5: Human evaluation (3 raters × 20 outputs)**
- Current evaluation: keyword counting (automated) + qualitative assessment (described but not specified)
- Request 3 team members to rate 20 steering outputs on: (a) Does it mention SF/Bay Bridge? (b) Is it coherent? (c) Is it "themed" (like Golden Gate Claude) vs. "repetitive tokens"?
- Would directly address the "coherent fixation vs. keyword flooding" distinction
- Cost: ~2 hours total

**E6: 131K dictionary scan for Bay Bridge**
- Currently tested: 16K and 65K. The claim is "no unified Bay Bridge feature at any tested resolution."
- GemmaScope offers 131K dictionaries. Testing this would either (a) find a Bay Bridge feature, which would be a great positive result, or (b) confirm decomposition at 131K, which would strengthen the prominence gradient claim.
- Cost: ~4 hours (API-heavy scan)

**E7: Add 6+ more landmarks to prominence gradient**
- Currently 9 landmarks across 3 tiers. The prominence gradient claim would be more convincing with 15+.
- Good additions: Times Square (very high), Lombard Street (moderate-high), Bay Bridge (current), Golden Gate (current), Pacific Coast Highway (moderate), Hayward-San Mateo Bridge (low-moderate), Antioch Bridge (low)
- More data points make the scatter plot (fig10 redesign) much more convincing
- Cost: ~3 hours

### Lower Impact

**E8: Cross-lingual steering test**
- The logit lens reveals bridge features promote puente (Spanish), Brücke (German), jembatan (Indonesian)
- Test: Does steering feature L22:3077 (multilingual bridge) redirect generation in Spanish or German toward bridge-related content?
- This is a genuinely novel test of cross-lingual feature universality
- Cost: ~2 hours

**E9: 131K scan on Gemma 3**
- GemmaScope 2 offers 262K dictionaries (already scanned). The claim is composite Bay+Bridge features were found in Gemma 3 but no unified BB feature.
- Verify that at the highest resolution tested, no unified feature emerges.
- Cost: Already done (gemma3_262k_scan.json exists)! Just make sure this result is reported clearly.

---

## 5. Code Quality

### Critical Fixes

**C1: Dead file reference in stats_analysis.py**
- `stats_analysis.py` line ~57: `open("steering_robustness_results.json")` — this file does not appear to exist in `data/`. The robustness data may be in `statistical_analysis.json` or embedded in `high_strength_steering.json`. Fix this reference before the final push.

**C2: Archive superseded figure generation scripts**
- `12_generate_figures.py` and `13_updated_figures.py` are superseded by `final_figures.py`. Move them to `experiments/archive/` or add a docstring warning "SUPERSEDED — use final_figures.py instead." They generate stale figures and would confuse a new reader.

**C3: Notebook currency**
- The three notebooks (`01_feature_discovery.ipynb`, `02_feature_steering.ipynb`, `03_evaluation.ipynb`) may have outdated API calls. Specifically:
  - `neuronpedia_client.py` was refactored for Gemma 3 support (commit a048ae2)
  - The `sae.cfg.metadata["hook_name"]` vs. `sae.cfg.hook_name` change (noted in CLAUDE.md)
  - Quick fix: run each notebook cell by cell and update any broken imports/calls

### Medium Priority

**C4: Add a top-level experiment runner / README**
- 36 experiment scripts is overwhelming for a new reader. Add `experiments/README.md` with a dependency graph: which scripts must be run before which, which are standalone, which are Gemma 2 vs. Gemma 3.

**C5: Docstrings for key functions in feature_analysis.py**
- `feature_analysis.py` is 1,096 lines. The `FeatureSteering` and `FeatureDiscovery` classes need class-level docstrings explaining what state they maintain and the intended workflow.

**C6: Consolidate novel_01 and novel_01b**
- `novel_01_feature_arithmetic.py` and `novel_01b_feature_arithmetic_v2.py` are redundant. `v2` supersedes `v1`. Move `v1` to archive and rename `v2` to `novel_01_feature_arithmetic.py`.

**C7: Large JSON files in git**
- `bay_bridge_topk_all_layers.json` (41 MB) and `ggb_topk_all_layers.json` (41 MB) are too large for a clean repo. Add to `.gitignore` and document how to regenerate them (the scripts already exist: `02_bay_bridge_topk_scan.py` and `03_ggb_topk_scan.py`).

### Low Priority

**C8: requirements-lock.txt vs requirements.txt**
- Good practice to have both. Make sure `requirements-lock.txt` is not committed to git (users should pip-compile themselves) or explicitly document it as the dev-tested snapshot.

**C9: .env.example completeness**
- Verify `.env.example` includes all required keys: `NEURONPEDIA_API_KEY` and `HF_TOKEN`. If Gemma 3 requires a separate token or endpoint, document it.

---

## 6. Narrative Arc

The project has a compelling story. Here's the clearest way to tell it:

### Recommended Structure (Poster / Presentation)

```
HOOK (30 seconds)
  "Anthropic showed you can give Claude 3 Sonnet a 'Golden Gate Bridge obsession'
   by clamping a single internal feature. We tried this on a 35× smaller model —
   and used a less famous bridge as our target."

SETUP (1 minute)
  - Gemma 2 2B + GemmaScope SAEs (open-source, runs on a laptop)
  - Target: the Bay Bridge — same city, far less famous
  - Why? Tests whether SAE features are "real" semantic primitives or statistical frequency artifacts

FINDING 1: THE SF FEATURE EXISTS AND WORKS (1 minute)
  → fig1: Feature 4183 fires on SF content, zero on controls
  → fig6: Phase transition — at 5x, model starts mentioning SF in response to unrelated prompts
  ⚠️ BUT: "works" means keyword flooding, not coherent themed conversation
     Compare: Anthropic's Claude says "As a bridge spanning the bay..."
     Ours says: "SF Chronicle SFSF SFSF Marin Marin Marin..."
  → This is still a real effect, just more degraded at 2B scale

FINDING 2: NO BAY BRIDGE FEATURE EXISTS (1 minute)
  → fig3/fig4: The Bay Bridge decomposes into 3 generic components
  → This is the central novel finding — cultural prominence predicts feature formation
  → fig10: Eiffel Tower / GGB → dedicated features; Bay Bridge → components; Carquinez → nothing

FINDING 3: THE FEATURE IS CAUSAL (30 seconds)
  → fig11: Negative steering at -3x: model confabulates an Atlantic "City of Love"
  → This rules out mere correlation — suppressing the feature eliminates the knowledge

FINDING 4: ARCHITECTURE MATTERS (30 seconds)
  → fig12: Gemma 3 1B: 0% fixation at all scales tested
  → The steering vector disrupts output (gibberish) but never redirects it
  → Multiple possible explanations: QK-norm, reduced d_model, feature geometry (see paper)

IMPLICATION (30 seconds)
  → fig13: Feature steering overrides safety instructions 75% of the time
  → Activation-space attacks bypass text-level safety training
  → Cultural prominence predicts what's findable in activation space
```

### What the Story Should NOT Do

- Claim "feature steering generalizes" without the degradation qualifier
- Present feature arithmetic (1.4% success) as a positive result
- Overstate the Gemma 3 failure without acknowledging the confounds
- Let the "75% safety override" stand without noting it's 12/16 binary outcomes

### Key Tension to Foreground

The most intellectually interesting tension in the project:

> "We replicated the Golden Gate Claude effect — but only partially. The feature exists, it's causal, and it steers. But at this scale, it produces keyword flooding rather than coherent identity fixation. This raises a question: is the Golden Gate Claude result robust, or does it rely on the model being large enough to maintain coherent generation despite the perturbation?"

This question is implicit in the writeup but should be stated explicitly. It connects to the Gemma 3 failure: as model size decreases (from 70B → 2B → 1B), steering becomes either less coherent (2B) or ineffective entirely (1B). Size and architecture may be prerequisites for the qualitative behavior Anthropic reported.

---

## 7. Priority Ordering

Work ordered by impact-to-effort ratio. The poster is May 11–15, 2026 — approximately 6 weeks from now.

### Week 1–2 (Highest Impact)

| # | Task | Owner | Hours | Impact |
|---|------|-------|-------|--------|
| P1 | Fix README TL;DR to add degradation qualifier | Any | 0.5 | HIGH — first thing every reader sees |
| P2 | Add 95% CI bands to fig6 (local steering phase transition) | Arul | 2 | HIGH — main result figure |
| P3 | Add output quality degradation panel to fig6 (TTR or quote) | Arul | 2 | HIGH — prevents misleading interpretation |
| P4 | Fix stats_analysis.py broken file reference | Arul | 1 | HIGH — broken analysis tool |
| P5 | Re-run key steering with n=20 responses (E1) | Any | 3 | HIGH — tightens all claims |
| P6 | Add quote boxes to fig11 (negative steering) and fig12 (cross-model) | Any | 2 | HIGH — makes results concrete |

### Week 2–3 (Medium Impact)

| # | Task | Owner | Hours | Impact |
|---|------|-------|-------|--------|
| P7 | Fine-grained scale sweep 2x, 4x (E2) | Any | 1.5 | MEDIUM — locates phase transition precisely |
| P8 | d_model-normalized Gemma 3 steering (E3) | Arul/Edward | 3 | MEDIUM — rules out key confound |
| P9 | Add binomial test to 75% safety override claim | Any | 0.5 | MEDIUM — turns a weak claim into statistically significant |
| P10 | Archive 12_generate_figures.py and 13_updated_figures.py | Any | 0.5 | MEDIUM — code hygiene |
| P11 | Run notebooks end-to-end and fix broken cells | Any | 3 | MEDIUM — reproducibility |
| P12 | Add experiments/README.md with dependency graph | Any | 2 | MEDIUM — onboarding clarity |

### Week 3–4 (Poster-Specific)

| # | Task | Owner | Hours | Impact |
|---|------|-------|-------|--------|
| P13 | Redesign fig10 as scatter plot with prominence proxy estimates | Arul | 3 | MEDIUM — makes cultural gradient argument more quantitative |
| P14 | Redesign fig4 to include GGB comparison panel | Any | 2 | MEDIUM — contrast makes BB decomposition striking |
| P15 | 3-value color scale on fig13 (robustness heatmap) | Any | 1.5 | MEDIUM — prevents "resists via collapse" misread |
| P16 | Human evaluation of 20 outputs (E5) | All 3 | 2 | MEDIUM — validates fixation metric |
| P17 | 131K scan for Bay Bridge (E6) | Any | 4 | LOWER — but high payoff if a BB feature exists |

### Week 4–5 (Optional Enrichments)

| # | Task | Owner | Hours | Impact |
|---|------|-------|-------|--------|
| P18 | Add 6+ landmarks to prominence gradient (E7) | Any | 3 | LOWER |
| P19 | Cross-lingual steering test (E8) | Any | 2 | LOWER (but charming) |
| P20 | Consolidate novel_01 and novel_01b | Any | 0.5 | LOW |
| P21 | Gitignore the two 41 MB JSON scans | Any | 0.5 | LOW |
| P22 | Add "compared to Anthropic's output" direct quote to research_summary.md | Any | 0.5 | MEDIUM (easy win) |

---

## 8. Parallel Workstream Assignments

Four workstreams can proceed in parallel without blocking each other:

### Workstream A: Figure Polish
**Owner:** Arul (code)
**Tasks:** P2, P3, P6, P13, P14, P15
**Goal:** All 14 publication figures have error bars, clear annotations, and accurate qualitative claims. fig6 (phase transition) and fig11 (negative steering) are the priority.

### Workstream B: Narrative and Writeup
**Owner:** Edward or Jeremy
**Tasks:** P1, P9, P22, P12
**Goal:** README TL;DR accurately reflects degraded fixation vs. coherent fixation distinction. Research summary has binomial test for 75% claim. experiments/README.md exists.

### Workstream C: Additional Experiments
**Owner:** Any (Arul for code-heavy)
**Tasks:** P5 (n=20), P7 (fine-grained sweep), P8 (normalized Gemma 3), P16 (human eval)
**Goal:** Key fixation rate claims backed by n≥20; Gemma 3 scale confound ruled out or confirmed.

### Workstream D: Code and Reproducibility
**Owner:** Arul
**Tasks:** P4, P10, P11, P20, P21
**Goal:** stats_analysis.py runs clean, notebooks run end-to-end, dead code archived, large files gitignored.

---

## 9. Risk Log

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| n=20 re-run changes the fixation rates significantly | Low | High | Accept and update claims. The directional trend (phase transition) is robust. |
| d_model-normalized Gemma 3 steering still shows 0% | Medium | Low | Strengthens architectural robustness claim — document as ruling out scale confound |
| 131K scan reveals a unified Bay Bridge feature | Low | HIGH | This would be the best possible result — update prominence gradient claim to "threshold above 65K" |
| Notebooks don't run cleanly | Medium | Medium | Fix incrementally; the experiment scripts are the primary reproducibility path |
| Poster deadline before all improvements complete | Medium | Medium | Prioritize P1–P6 (all high-impact, low-effort). Everything else is optional enrichment. |

---

## 10. Files to Read for Context (Quick Reference for Subagents)

| File | Relevance |
|---|---|
| `docs/research_summary.md` | Full analysis with all tables — the authoritative writeup |
| `experiments/final_figures.py` | Generates fig10–fig14; start here for figure improvements |
| `experiments/10_local_steering.py` | Key experiment script for phase transition; re-run with n=20 |
| `experiments/novel_03_negative_steering.py` | Negative steering experiment (most compelling finding) |
| `experiments/stats_analysis.py` | Statistical analysis; has broken file reference to fix |
| `data/local_steering_results.json` | Local steering data (45 KB); add more conditions here |
| `data/prominence_gradient_results.json` | 605 KB; source for fig10 |
| `src/keyword_utils.py` | Canonical fixation metric — do not redefine elsewhere |
| `src/experiment_utils.py` | n, device, seed utilities |

---

*End of MASTER_PLAN.md — 2026-03-31*
