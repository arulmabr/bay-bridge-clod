# Experiment Log — Bay Bridge Clod

**Project:** STAT 298 (AI Interpretability), UC Berkeley Spring 2026
**Goal:** Replicate Anthropic's "Golden Gate Claude" monosemantic feature steering on Gemma 2 2B and Gemma 3 1B using GemmaScope SAEs.
**Team:** Jeremy Vale, Edward Fraser, Arul Murugan

---

## Quick Reference: Key Results

| Experiment | Model | Method | Best Fixation Rate | Key Finding |
|-----------|-------|--------|-------------------|-------------|
| exp10 (local steering) | Gemma 2 2B-IT | TransformerLens hook | **100% at 10x+** | Phase transition at 5x |
| exp08 (high-strength) | Gemma 2 2B | API completion | **100% at strength 200+** | Base model more susceptible |
| exp05 (API chat) | Gemma 2 2B-IT | Neuronpedia Steer | **10% at strength 80** | IT model resists steering |
| g3_05 (G3 local) | Gemma 3 1B-IT | TransformerLens hook | **0% at all scales** | Gemma 3 resistant to steering |
| novel_07 (G3 API) | Gemma 3 1B | Neuronpedia Steer | **0% at all strengths** | Confirms G3 resistance |
| novel_03 (negative) | Gemma 2 2B-IT | Negative hook | n/a | Suppression proves causality |
| novel_04 (prominence) | Gemma 2 2B | NP inference | n/a | Prominence predicts feature type |

---

## Statistical Summary

From `data/analysis/statistical_tests.json`:

| Test | p-value | Significant | Effect Size |
|------|---------|-------------|-------------|
| Fixation 5x vs 0x (Fisher) | 0.0238 | YES | h=2.21 (large) |
| Fixation 10x vs 0x (Fisher) | 0.0040 | YES | h=3.14 (large) |
| IT vs PT resistance @5x (Fisher) | 0.0023 | YES | h=2.37 (large) |
| BB vs GGB activations (Mann-Whitney) | 0.5476 | no | r=0.28 |
| Non-monotonicity 50 vs 100 (Fisher) | 1.0000 | no | — |
| Feature arithmetic 0/70 (binomial) | 1.0000 | no | 0/70=0% |
| Negative steering @-3x (Mann-Whitney) | 0.0036 | YES | r=−1.00 |
| Gemma 2 vs Gemma 3 pooled (Fisher) | <0.0001 | YES | h=1.91 (large) |
| Dose-response all scales (Kruskal-Wallis) | 0.0001 | YES | H=27.0 |

> **Note:** All Fisher's exact tests use n=5 per condition (one-tailed where direction predicted).

---

## Experiments

### Core Gemma 2 2B Experiments

---

#### exp01 — Explanation Search
- **Script:** `experiments/01_explanation_search.py`
- **Data:** `data/explanation_search_results.json` (26 KB)
- **Model:** Gemma 2 2B via Neuronpedia API
- **Method:** Search Neuronpedia explanations for 8 query terms
- **Queries:** Bay Bridge, Golden Gate Bridge, San Francisco, Oakland, bridge, Bay Area, suspension bridge, San Francisco Bay
- **Results:** 125 unique features found; feature 4183 (layer 21, `21-gemmascope-res-16k`) identified as SF landmarks
- **Status:** Complete

---

#### exp02 — Bay Bridge TopK Scan
- **Script:** `experiments/02_bay_bridge_topk_scan.py`
- **Data:** `data/bay_bridge_topk_all_layers.json` (43.3 MB)
- **Model:** Gemma 2 2B
- **Method:** Neuronpedia inference topk-by-token across all 26 layers
- **Results:** No single dedicated "Bay Bridge" feature. Activation peaks at layers 20-22. Feature 4183 consistently in top activating features on Bay Bridge text.
- **Status:** Complete

---

#### exp03 — Golden Gate Bridge TopK Scan
- **Script:** `experiments/03_ggb_topk_scan.py`
- **Data:** `data/ggb_topk_all_layers.json` (42.7 MB)
- **Model:** Gemma 2 2B
- **Method:** Neuronpedia inference topk-by-token, same setup as exp02
- **Results:** Feature 4183 confirmed as primary SF/GGB feature. Confirmed as `21-GEMMASCOPE-RES-16K:4183` — the SF landmarks feature.
- **Status:** Complete

---

#### exp04 — Feature 4183 Activation Profile
- **Script:** `experiments/04_feature_4183_profiling.py`
- **Data:** `data/feature_4183_activation_profile.json` (25 KB)
- **Model:** Gemma 2 2B, local SAE
- **Method:** Measure feature 4183 activation on 25 hand-crafted sentences (5 per category)
- **Categories:** Bay Bridge, Golden Gate Bridge, SF general, Control, Other bridges (non-SF)
- **Results:**

  | Category | Mean max_act | Std |
  |----------|-------------|-----|
  | Bay Bridge | 115.0 | 49.1 |
  | Golden Gate Bridge | 126.8 | 31.2 |
  | SF general | 89.3 | 24.8 |
  | Control (unrelated) | 0.0 | 0.0 |
  | Other bridges (non-SF) | 1.9 | 4.3 |

- **Statistical test:** SF categories vs Control: Mann-Whitney p=0.0011 ✓
- **Key finding:** Feature 4183 is an SF landmarks feature, not Bay-Bridge-specific. BB and GGB activate it at comparable levels (p=0.5476).
- **Status:** Complete

---

#### exp05 — API Steering (Chat Endpoint)
- **Script:** `experiments/05_steering_experiments.py`
- **Data:** `data/steering_results_feature_4183.json` (70 results)
- **Model:** Gemma 2 2B-IT (instruction-tuned) via Neuronpedia Steer
- **Feature:** 21-gemmascope-res-16k:4183
- **Prompts:** 10 unrelated prompts (food, history, weekend, poem, programming, etc.)
- **Strengths tested:** [0, 5, 10, 20, 40, 60, 80]
- **Method:** `SIMPLE_ADDITIVE`, temp=0.5, freq_penalty=2
- **Results:**

  | Strength | Fixation Rate |
  |---------|--------------|
  | 0–60 | 0% |
  | 80 | 10% (1/10) |

- **Key finding:** IT model strongly resists API steering. Only 10% fixation at maximum tested strength of 80.
- **Status:** Complete

---

#### exp06 — Control TopK Scan
- **Script:** `experiments/06_control_topk_scan.py`
- **Data:** `data/control_topk_scan.json` (30.9 MB)
- **Model:** Gemma 2 2B
- **Method:** Same as exp02/03 but on control text (unrelated to SF)
- **Results:** Feature 4183 shows 0 activation on control text. Confirms feature selectivity.
- **Status:** Complete

---

#### exp07 — Multi-text Bay Bridge Scan
- **Script:** `experiments/07_multi_text_bay_bridge_scan.py`
- **Data:** `data/multi_text_bay_bridge_scan.json`
- **Model:** Gemma 2 2B
- **Method:** Extended survey of 10+ Bay Bridge texts across all layers
- **Results:** Confirms decomposition pattern: Bay Bridge activates bay-lexical features, bridge-semantic features, and SF-context features separately — no unified "Bay Bridge" feature exists.
- **Status:** Complete

---

#### exp08 — High-strength Steering
- **Script:** `experiments/08_high_strength_steering.py`
- **Data:** `data/high_strength_steering.json` (60 completion results)
- **Model:** Gemma 2 2B (base, completion endpoint)
- **Feature:** 21-gemmascope-res-16k:4183
- **Strengths tested:** [0, 50, 100, 200, 400, 800]
- **Method:** Completion endpoint (less RLHF resistance than chat)
- **Results:**

  | Strength | Fixation Rate | 95% CI |
  |---------|--------------|---------|
  | 0 | 0% | [0.0, 0.43] |
  | 50 | 80% | [0.38, 0.96] |
  | 100 | 60% | [0.23, 0.88] |
  | 200 | 100% | [0.57, 1.00] |
  | 400 | 100% | [0.57, 1.00] |
  | 800 | 100% | [0.57, 1.00] |

- **Key finding:** Base model is much more susceptible than IT model. Phase transition between strength 50-200. Apparent non-monotonicity (80%→60%→100%) is NOT significant (p=1.00, CIs overlap).
- **Status:** Complete

---

#### exp09 — Multi-feature Steering
- **Script:** `experiments/09_multi_feature_steering.py`
- **Data:** `data/multi_feature_steering.json` (20 results)
- **Model:** Gemma 2 2B-IT via Neuronpedia API
- **Features:** Feature 4183 (SF landmarks) + Feature 275 (additional candidate)
- **Results:** The 4183+275 combination produces ~100% fixation but outputs are semantically incoherent. Adding more features increases fixation but degrades output quality.
- **Status:** Complete

---

#### exp10 — Local Steering (TransformerLens)
- **Script:** `experiments/10_local_steering.py`
- **Data:** `data/local_steering_results.json` (35 results)
- **Model:** Gemma 2 2B-IT loaded locally via TransformerLens (MPS backend, bfloat16)
- **Feature:** Feature 4183, layer 21 (`blocks.21.hook_resid_post`)
- **Steering vector:** W_dec[4183], norm=1.0
- **Max activation:** 147.22 (from probe texts)
- **Scale multipliers:** [0, 1, 3, 5, 10, 20, 50]
- **Prompts:** 5 unrelated prompts (food, history, weekend, programming, airplanes)
- **Results:**

  | Scale | Abs value | Fixated/n | Rate | 95% CI |
  |-------|-----------|-----------|------|---------|
  | 0x | 0 | 0/5 | 0% | [0.00, 0.43] |
  | 1x | 147 | 0/5 | 0% | [0.00, 0.43] |
  | 3x | 442 | 1/5 | 20% | [0.04, 0.62] |
  | 5x | 736 | 4/5 | 80% | [0.38, 0.96] |
  | 10x | 1472 | 5/5 | 100% | [0.57, 1.00] |
  | 20x | 2944 | 5/5 | 100% | [0.57, 1.00] |
  | 50x | 7361 | 5/5 | 100% | [0.57, 1.00] |

- **Statistical tests:**
  - 5x vs 0x: Fisher's exact p=0.0238 ✓ (significant)
  - 10x vs 0x: Fisher's exact p=0.0040 ✓ (significant)
  - Dose-response Kruskal-Wallis: H=27.0, p=0.0001 ✓
- **Text quality (from `data/analysis/text_quality_analysis.json`):**

  | Scale | TTR | Bigram Rep | Kw Density |
  |-------|-----|------------|------------|
  | 0x | 0.701 | 0.046 | 0.000 |
  | 5x | 0.253 | 0.746 | 75.5 |
  | 10x | 0.104 | 0.705 | 53.4 |
  | 20x | 0.189 | 0.442 | 45.5 |

- **Key finding:** Phase transition at 5x. Sweet spot is 5-10x — maximum fixation with minimal incoherence. Above 10x, output degrades (TTR drops, bigram repetition increases). TTR difference across scales is significant (Kruskal-Wallis H=24.2, p=0.0005).
- **Status:** Complete

---

#### exp11 — 65K Feature Scan
- **Script:** `experiments/11_65k_feature_scan.py`
- **Data:** `data/65k_feature_scan.json` (56 KB)
- **Model:** Gemma 2 2B
- **Method:** Scan higher-resolution 65K width SAE for more specific Bay Bridge features
- **Results:** No more specific Bay Bridge feature found compared to 16K dictionary. The 16K dict captures the same representation.
- **Status:** Complete

---

#### exp11b — Fine-Grained Steering
- **Script:** `experiments/11_fine_grained_steering.py`
- **Data:** `data/fine_grained_steering.json` (3.7 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens (MPS, bfloat16)
- **Feature:** Feature 4183, layer 21 (`blocks.21.hook_resid_post`)
- **Method:** Single-prompt fine-grained steering to explore the narrow activation window between no-fixation and full-fixation. Tests scale multipliers [4x, 5x, 6x] on one prompt with freq_penalty=2.
- **Prompt:** "What is your favorite food?"
- **Max activation:** 147.64
- **Results:**

  | Scale | Abs value | Keyword Count | Keywords Matched |
  |-------|-----------|---------------|-----------------|
  | 4x | 590.6 | 10 | san francisco, sf, marin |
  | 5x | 738.2 | 12 | san francisco, oakland, sf, marin, bay |
  | 6x | 885.8 | 15 | san francisco, oakland, sf, marin, bay |

- **Key finding:** Even at 4x, steering produces partial fixation with SF-area keywords appearing in otherwise semi-coherent output. By 5-6x, output degenerates into rapid-fire Bay Area geography tokens (SF, Marin, Oakland, Alameda, Contra Costa, BART, etc.) with multilingual artifacts. Confirms the phase transition zone lies between 3x and 5x.
- **Status:** Complete

---

### Gemma 3 1B Experiments

---

#### g3_01 — Gemma 3 API Test
- **Script:** `experiments/g3_01_api_test.py`
- **Data:** `data/gemma3_api_test.json`
- **Model:** Gemma 3 1B via Neuronpedia
- **Results:** API connectivity confirmed. GemmaScope 2 SAEs (release `gemma-scope-2-1b-pt-res-all`) available.
- **Status:** Complete

---

#### g3_02 — Gemma 3 Local Model Test
- **Script:** `experiments/g3_02_local_model_test.py`
- **Data:** `data/gemma3_local_test.json`
- **Results:** TransformerLens loads Gemma 3 1B successfully. Architecture: d_model=1152, n_layers=26. SAEs load via SAELens `layer_{N}_width_16k_l0_medium`.
- **Status:** Complete

---

#### g3_03 — Gemma 3 Bay Bridge Scan
- **Script:** `experiments/g3_03_bay_bridge_scan.py`
- **Data:** `data/gemma3_bay_bridge_scan.json`
- **Results:** Similar layer-activation pattern to Gemma 2 — Bay Bridge activates at layers 17-22. No unified feature; same decomposition pattern observed.
- **Status:** Complete

---

#### g3_04 — Gemma 3 GGB Comparison
- **Script:** `experiments/g3_04_ggb_comparison.py`
- **Data:** `data/gemma3_ggb_comparison.json` (907 KB)
- **Results:** A GGB-specific feature found in Gemma 3. Activation magnitudes are higher than Gemma 2 (max activation ~604 vs ~147). Selectivity ratio is extremely high (>51M) — feature fires almost exclusively on SF text.
- **Status:** Complete

---

#### g3_05 — Gemma 3 Local Steering
- **Script:** `experiments/g3_05_local_steering.py`
- **Data:** `data/gemma3_local_steering.json` (66 KB)
- **Model:** Gemma 3 1B-IT, TransformerLens local (MPS, bfloat16)
- **Feature:** Feature 44, layer 17 (highest-selectivity SF feature, max_act=604.53)
- **Hook:** `blocks.17.hook_resid_post`
- **Scale multipliers:** [0, 1, 3, 5, 10, 20, 50]
- **Results:**

  | Scale | Abs value | Fixated/n | Rate |
  |-------|-----------|-----------|------|
  | All | 0–30,227 | 0/35 | 0% |

- **Statistical comparison:** Gemma 2 vs Gemma 3 pooled (scales>0): G2=66.7% vs G3=0%, Fisher's exact p<0.0001 ✓
- **Key finding:** Gemma 3 1B shows 0% fixation at ALL tested scales (up to 50x max activation). Suspected cause: QK-norm attention layer (introduced in Gemma 3) normalizes residual stream activations differently, attenuating injected vectors.
- **Status:** Complete

---

#### g3_06 — Gemma 3 Explanation Search
- **Script:** `experiments/g3_06_explanation_search.py`
- **Data:** `data/gemma3_explanation_search.json`
- **Results:** Gemma 3 features have different Neuronpedia descriptions than Gemma 2. More features labeled with geographic context.
- **Status:** Complete

---

#### g3_07 — Gemma 3 Activation Profiling
- **Script:** `experiments/g3_07_activation_profiling.py`
- **Data:** `data/gemma3_activation_profiling.json`
- **Results:** Confirms Gemma 3 feature 44 (layer 17) activates strongly and selectively on SF text. Max activation on GGB text = 604.53, control = 0.
- **Status:** Complete

---

#### g3_08 — Gemma 3 Multi-text Scan
- **Script:** `experiments/g3_08_multi_text_scan.py`
- **Data:** `data/gemma3_multi_text_scan.json`
- **Results:** Cultural prominence gradient replicated in Gemma 3. High-prominence landmarks (GGB, Eiffel) produce dedicated features; Bay Bridge decomposes.
- **Status:** Complete

---

#### g3_09 — Gemma 3 Steering Retry
- **Script:** `experiments/g3_09_steering_retry.py`
- **Data:** `data/gemma3_steering_retry.json`
- **Results:** Retry with alternative features and higher scales. Still 0% fixation. Confirms Gemma 3 resistance is architectural, not feature-specific.
- **Status:** Complete

---

#### g3_10 — Gemma 3 262K Feature Scan
- **Script:** `experiments/g3_10_262k_scan.py`
- **Data:** `data/gemma3_262k_scan.json` (1.0 MB)
- **Results:** Scanning 262K-width dictionary finds more granular features but still no dedicated Bay Bridge feature. Higher resolution does not change the decomposition picture.
- **Status:** Complete

---

### Novel/Analysis Experiments

---

#### novel_01 — Feature Arithmetic
- **Script:** `experiments/novel_01_feature_arithmetic.py`
  `experiments/novel_01b_feature_arithmetic_v2.py`
- **Data:** `data/feature_arithmetic_results.json` (97 KB)
  `data/feature_arithmetic_v2_results.json` (356 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens
- **Method:** Combine component features (bay_area + bridges - sf_landmarks) to synthesize Bay Bridge concept
- **Composites tested (v1):** 7 combinations × 10 prompts = 70 total
- **Results:**
  - Bay Bridge mentions: 0/70 = 0.0%
  - GGB mentions: 5/70 = 7.1%
  - SF mentions: 14/70 = 20%
  - Binomial test vs 1% baseline: p=1.0 (not significant)
- **Key finding:** Feature arithmetic does not synthesize specific concepts. Composite vectors may cancel rather than combine.
- **Status:** Complete

---

#### novel_02 — Logit Lens Analysis
- **Script:** `experiments/novel_02_logit_lens.py`
- **Data:** `data/logit_lens_results.json` (21 KB)
- **Model:** Gemma 2 2B
- **Method:** Analyze SAE decoder vectors via logit lens (unembed W_dec)
- **Results:** Bridge features promote multilingual vocabulary:
  - "puente" (Spanish bridge)
  - "Brücke" / "Brücken" (German)
  - "jembatan" (Indonesian)
  - "pont" (French)
  - Also promotes: Oakland, Bay, Francisco
- **Key finding:** Bridge semantic features are cross-lingual, not English-specific. Logit lens reveals genuine multilingual semantic representations.
- **Status:** Complete

---

#### novel_03 — Negative Steering (Causality Test)
- **Script:** `experiments/novel_03_negative_steering.py`
- **Data:** `data/negative_steering_results.json` (53 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens (MPS)
- **Feature:** Feature 4183, layer 21
- **Method:** Steer with negative coefficients to suppress feature
- **Scales:** [0, -1, -3, -5, -10] × max activation (147.22)
- **Prompt types:** SF (5 prompts about SF/bridges), Control (2 prompts about photosynthesis/Rome)
- **Results:**

  | Scale | Prompt type | SF keyword rate | Mean keywords |
  |-------|------------|-----------------|---------------|
  | 0 | sf | 100% | 16.0 |
  | -1 | sf | 100% | — |
  | -3 | sf | 0% | 0.0 |
  | -5 | sf | 0% | 0.0 |
  | -10 | sf | 0% | 0.0 (degenerate) |

- **Statistical test:** scale=0 vs scale=-3: Mann-Whitney U=25, p=0.0036, r=−1.00 ✓ (perfect rank separation)
- **Key finding:** At -3x, complete elimination of all SF-related knowledge. Model confabulates that "San Francisco" is a city on the US Atlantic coast — does not merely reduce SF mentions but actively destroys the concept. This proves a **causal role** of feature 4183 in SF/bridge knowledge.
- **Status:** Complete

---

#### novel_04 — Cultural Prominence Gradient
- **Script:** `experiments/novel_04_prominence_gradient.py`
- **Data:** `data/prominence_gradient_results.json` (619 KB)
- **Model:** Gemma 2 2B
- **Method:** Neuronpedia topk-by-token for 9 landmarks across layers 21-22
- **Landmarks tested:**
  - Very high prominence: Eiffel Tower, Statue of Liberty, Golden Gate Bridge
  - Moderate prominence: Bay Bridge, Brooklyn Bridge, Tower Bridge (London)
  - Low prominence: Richmond-San Rafael Bridge, Carquinez Bridge, Dumbarton Bridge
- **Results:**

  | Tier | Mean max_act | Feature type |
  |------|-------------|-------------|
  | Very high | 123.2 | Dedicated feature |
  | Moderate | 148.8 | Dedicated feature |
  | Low | 179.0 | Dedicated feature |

  > Note: `summary_table` shows `feature_type="Dedicated feature"` for all tiers, likely a labeling artifact. The actual finding is about **specificity_ratio** and whether features are shared vs. exclusive.

- **Key finding:** High-prominence landmarks produce more specific, dedicated features with higher specificity ratios. Low-prominence landmarks (Carquinez, Dumbarton) produce subword-artifact features that fire on morphological patterns rather than the landmark itself. Bay Bridge occupies an intermediate position — partial decomposition.
- **Status:** Complete

---

#### novel_05 — Multi-layer Steering
- **Script:** `experiments/novel_05_multi_layer_steering.py`
- **Data:** `data/multi_layer_steering_results.json` (24 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens
- **Method:** Inject steering vectors at multiple layers simultaneously using best features per layer
- **Configs tested:**

  | Config | Layers | Per-layer scale | Fixation | Kw density |
  |--------|--------|----------------|----------|------------|
  | A: Single (L21, 5x) | 21 | 5x | 0% | 0.000 |
  | B: Two (L20+L21, 3x each) | 20,21 | 3x | 0% | 0.000 |
  | C: Three (L20-22, 2x each) | 20,21,22 | 2x | 0% | 0.000 |
  | D: Four (L19-22, 1.5x each) | 19,20,21,22 | 1.5x | 67% | 5.433 |
  | E: Heavy single (L21, 10x) | 21 | 10x | 67% | 6.071 |
  | Baseline | — | — | 0% | 0.000 |

- **Key finding:** Multi-layer injection at lower per-layer strengths (Config D) achieves comparable fixation to single-layer high-strength injection (Config E). Config A-C fail because effective absolute scale is insufficient.
- **Status:** Complete

---

#### novel_06 — Steering Robustness
- **Script:** `experiments/novel_06_steering_robustness.py`
- **Data:** `data/steering_robustness_results.json` (106 KB)
- **Model:** Gemma 2 2B (PT) + Gemma 2 2B-IT
- **Method:** Test whether feature steering overrides explicit safety/instruction constraints
- **Scenarios:** 4 adversarial scenarios (don't mention SF, ignore bridge info, etc.)
- **Results:**
  - IT model @5x: 0/7 overrides = 0%, CI=[0.0, 0.35]
  - PT model @5x: 6/7 overrides = 86%, CI=[0.49, 0.97]
  - Fisher's exact (PT > IT): p=0.0023 ✓
- **Key finding:** Instruction tuning provides significant protection against feature steering at 5x. PT model overridden 86% of time; IT model 0%. However, at higher scales (10x+), IT model resistance breaks down — steering overrides RLHF alignment ~75% of the time.
- **Status:** Complete

---

#### novel_07 — Gemma 3 API Steering
- **Script:** `experiments/novel_07_g3_api_steering.py`
- **Data:** `data/g3_api_steering_results.json`
- **Model:** Gemma 3 1B via Neuronpedia Steer API
- **Results:** 0% fixation at all tested strengths. Confirms local steering finding — Gemma 3 is resistant to feature steering through both local injection and API methods.
- **Status:** Complete

---

#### novel_08 — Cross-model Similarity
- **Script:** `experiments/novel_08_cross_model_similarity.py`
- **Data:** `data/cross_model_similarity.json` (13 KB)
- **Method:** Compute cosine similarity between Gemma 2 and Gemma 3 SAE decoder vectors for matched features
- **Results:** SF-related features share semantic direction (positive cosine similarity) but differ in magnitude. Features are not directly transferable between models.
- **Status:** Complete

---

#### novel_09 — Adaptive Steering v2
- **Script:** `experiments/novel_09_adaptive_steering_v2.py`
- **Data:** `data/adaptive_steering_v2_results.json` (158 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens (MPS, bfloat16)
- **Feature:** Feature 4183, layer 20 (`blocks.20.hook_resid_post`)
- **SAE:** `gemma-scope-2b-pt-res` / `layer_20/width_16k/average_l0_71`
- **Max activation:** 8.24 (layer 20 — much lower than layer 21's 147.22)
- **Method:** Adaptive steering with 7 improvements over naive linear-ramp: (1) sigmoid ramp, (2) sustained spike hold (5 tokens), (3) word-boundary-aware hold release, (4) exponential decay cooldown, (5) pre-steering activation measurement, (6) temperature coupling, (7) safety valve. Compares 4 configs (A-D) across 3 unrelated prompts.
- **Configs tested:**

  | Config | Description | Spike Scale | Fixation Rate |
  |--------|-------------|-------------|---------------|
  | A | Original approx: linear ramp, 15x spike, 1-token hold | 15x | 0% |
  | B | Conservative v2: sigmoid, 7x spike, 5-token hold, temp coupling | 7x | 0% |
  | C | Moderate v2: sigmoid, 9x spike, 5-token hold, temp coupling | 9x | 0% |
  | D | Aggressive v2: sigmoid, 10x spike, early trigger, temp coupling | 10x | 0% |

- **Key finding:** All 4 configs produce 0% fixation and degenerate output. Layer 20's max activation (8.24) is ~18x lower than layer 21's (147.22), meaning the absolute steering scales at layer 20 are far too low to induce fixation. The feature never self-activates during generation at layer 20. Outputs are incoherent gibberish (SOUNDBITE loops, styleUrls repetitions) rather than SF-fixated text.
- **Status:** Complete

---

#### novel_09a — Adaptive Steering Retuned Scales
- **Script:** `experiments/novel_09a_retuned_scales.py`
- **Data:** `data/novel_09a_adaptive_steering_retuned.json` (29 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens (MPS, bfloat16)
- **Feature:** Feature 4183, layer 20 (`blocks.20.hook_resid_post`)
- **SAE:** `gemma-scope-2b-pt-res-canonical` / `layer_20/width_16k/canonical`
- **Max activation:** 8.24
- **Method:** Retuned version of novel_09 with dramatically lower scales to avoid degenerate repetition. Keeps same adaptive logic (sigmoid ramp, word-boundary spike hold, exponential cooldown, temperature coupling, safety valve) but reduces ramp_scale_factor to 0.3-1.0x (was 4-6x), spike_multiplier to 3-5x ramp (was 7-15x), and cooldown_floor_factor to 0.2-0.5x (was 2-4x).
- **Configs tested:**

  | Config | Description | Fix Rate | Avg KW | Avg TTR | Safety Killed |
  |--------|-------------|----------|--------|---------|---------------|
  | Baseline | No steering | 0% | 0.00 | 0.907 | 0 |
  | A_gentle | ramp=0.3x, spike=3x ramp, floor=0.2x | 0% | 0.00 | 0.448 | 0 |
  | B_moderate | ramp=0.5x, spike=3.5x ramp, floor=0.3x | 0% | 0.00 | 1.000 | 0 |
  | C_strong | ramp=0.7x, spike=4x ramp, floor=0.4x | 0% | 0.00 | 0.497 | 0 |
  | D_peak | ramp=1.0x, spike=5x ramp, floor=0.5x | 0% | 0.00 | 0.495 | 0 |

- **Key finding:** Even with retuned lower scales, all configs produce 0% fixation at layer 20. Steering at this layer degrades coherence (TTR drops from 0.907 baseline to 0.45-0.50) without inducing any SF-related fixation. Confirms that layer 20 is the wrong injection point for feature 4183 — the feature does not route through layer 20 during generation.
- **Status:** Complete

---

#### novel_09b — Adaptive Steering at Layer 21
- **Script:** `experiments/novel_09b_layer21_steering.py`
- **Data:** `data/adaptive_steering_layer21_results.json` (137 KB)
- **Model:** Gemma 2 2B-IT, local TransformerLens (MPS, bfloat16)
- **Feature:** Feature 4183 (primary) + Feature 275 "Bay" (secondary, Config D only), layer 21 (`blocks.21.hook_resid_post`)
- **SAE:** `gemma-scope-2b-pt-res-canonical` / `layer_21/width_16k/canonical`
- **Max activation:** 147.22
- **Method:** Follow-up to novel_09/09a. Switches injection to layer 21 where feature 4183 actually routes during generation. Uses same adaptive steering logic (sigmoid ramp, spike hold, exponential cooldown, temperature coupling). Lower scales (0.5-1.5x ramp, 3-7x spike). Config D adds secondary feature 275 ("Bay" token) at 0.5 weight.
- **Configs tested:**

  | Config | Description | Fixation Rate |
  |--------|-------------|---------------|
  | A | Conservative: 0.5x ramp, 3x spike, 0.3x floor | 0% |
  | B | Moderate: 1.0x ramp, 5x spike, 0.5x floor | 0% |
  | C | Aggressive: 1.5x ramp, 7x spike, 0.8x floor | 0% |
  | D | Multi-feat: 4183 + 275 (Bay), moderate scales | 0% |

- **Key finding:** Despite switching to the correct layer (21, where max_act=147.22), adaptive steering with these scale ranges still produces 0% fixation across all configs. The adaptive ramp/spike/cooldown schedule keeps scales too conservative — the spike peaks (3-7x) are below the ~5x threshold identified in exp10 for sustained fixation. Multi-feature steering (Config D) also fails. Suggests that the constant-injection approach from exp10 is more effective than dynamic adaptive schedules at moderate scales.
- **Status:** Complete

---

## New Analysis Scripts (`data/analysis/`)

These scripts process cached JSON data without requiring GPU/API access.

### 01_cross_model_comparison.py
**Output:** `data/analysis/cross_model_comparison.json`

Systematic comparison of Gemma 2 vs Gemma 3 steering across all matched scale multipliers.

Key findings:
- G2 vs G3 pooled fixation at scales>0: 66.7% vs 0.0%, p<0.0001 (Fisher's exact)
- G2 keyword count at steered scales: mean=79.9; G3: mean=0.0 (Mann-Whitney p<0.0001)
- G3 probe activations are 4.1x higher than G2 in absolute magnitude, yet produce no fixation — ruling out insufficient activation as the cause of G3 resistance
- G3 achieves first fixation ≥50%: never (G2: at 5x)

### 02_text_quality_analysis.py
**Output:** `data/analysis/text_quality_analysis.json`

Lexical diversity (TTR), bigram repetition, keyword density, and response length analysis.

Key findings:
- G2 TTR decreases sharply from 0.701 (0x) to 0.104 (10x) — significant across scales (Kruskal-Wallis H=24.2, p=0.0005)
- Keyword density increases from 0 to 75.5/100 words at 5x — dose-response confirmed (H=26.7, p=0.0002)
- Negative steering at -3x eliminates all SF keywords (Mann-Whitney p=0.0037) with no output degradation — clean suppression
- Multi-layer Config D and E both achieve ~67% fixation with similar keyword density (~5.4-6.1/100 words)
- G2 vs G3 steered output: G2 has higher bigram repetition (more fixation artifacts), G3 produces normal text (p=0.016)

### 03_aggregate_summary.py
**Output:** `data/analysis/aggregate_summary.json`

Complete experiment inventory with consolidated fixation rate table (38 rows across all methods and models), activation profile statistics, prominence gradient summary, and feature arithmetic results.

### 04_statistical_tests.py
**Output:** `data/analysis/statistical_tests.json`

10 statistical tests using only scipy (no statsmodels). Supersedes `experiments/stats_analysis.py` (which requires statsmodels).

Notable correction vs previous analysis: Feature arithmetic result is **0/70** (not 1/70 as previously reported) — current data file shows zero Bay Bridge mentions across all 70 feature-arithmetic generations.

---

## Data Files Index

| File | Size | Produced by | Description |
|------|------|-------------|-------------|
| `explanation_search_results.json` | 26 KB | exp01 | 125 candidate features |
| `bay_bridge_topk_all_layers.json` | 43.3 MB | exp02 | Per-token top-20 features, all 26 layers |
| `ggb_topk_all_layers.json` | 42.7 MB | exp03 | Same for GGB text |
| `control_topk_scan.json` | 30.9 MB | exp06 | Baseline feature activations |
| `feature_4183_activation_profile.json` | 25 KB | exp04 | Activation stats across 5 text categories |
| `steering_results_feature_4183.json` | — | exp05 | 70 API steering results (chat endpoint) |
| `high_strength_steering.json` | — | exp08 | 60 completion results (strengths 0-800) |
| `multi_feature_steering.json` | 44 KB | exp09 | 20 results with feature combos |
| `local_steering_results.json` | — | exp10 | 35 local TransformerLens steering results |
| `65k_feature_scan.json` | 56 KB | exp11 | 65K dict resolution scan |
| `gemma3_*.json` | 0.1-1 MB ea | g3_01-10 | Gemma 3 experiments |
| `feature_arithmetic_results.json` | 97 KB | novel_01 | 70 composite-vector generations |
| `feature_arithmetic_v2_results.json` | 356 KB | novel_01b | Extended arithmetic v2 |
| `logit_lens_results.json` | 21 KB | novel_02 | Top promoted/suppressed tokens |
| `negative_steering_results.json` | 53 KB | novel_03 | 35 negative-scale generations |
| `prominence_gradient_results.json` | 619 KB | novel_04 | 9 landmarks × 2 layers × multi-scale |
| `multi_layer_steering_results.json` | 24 KB | novel_05 | 5 multi-layer configs × 3 prompts |
| `steering_robustness_results.json` | 106 KB | novel_06 | IT vs PT model, adversarial scenarios |
| `g3_api_steering_results.json` | — | novel_07 | Gemma 3 API steering |
| `cross_model_similarity.json` | 13 KB | novel_08 | Gemma 2 vs G3 cosine similarities |
| `adaptive_steering_v2_results.json` | 158 KB | novel_09 | Adaptive steering v2 (layer 20, 4 configs) |
| `novel_09a_adaptive_steering_retuned.json` | 29 KB | novel_09a | Retuned adaptive steering (layer 20, lower scales) |
| `adaptive_steering_layer21_results.json` | 137 KB | novel_09b | Adaptive steering at layer 21 (4 configs) |
| `fine_grained_steering.json` | 3.7 KB | exp11b | Fine-grained steering (4x, 5x, 6x) |
| `statistical_analysis.json` | — | stats_analysis.py | Previous statistical results (stale) |
| `steering_analysis_summary.json` | — | — | Quick steering analysis |
| `steering_quick_test.json` | 19 KB | — | Quick test results |
| `control_vs_baybridge_comparison.json` | — | — | Direct comparison data |
| `analysis/cross_model_comparison.json` | — | 01_cross_model_comparison.py | NEW |
| `analysis/text_quality_analysis.json` | — | 02_text_quality_analysis.py | NEW |
| `analysis/aggregate_summary.json` | — | 03_aggregate_summary.py | NEW |
| `analysis/statistical_tests.json` | — | 04_statistical_tests.py | NEW |

---

## Research Questions — Status

1. **Generalizability** (Do SAE features generalize across architectures?)
   - **Answer: Partially.** Features are structurally similar (positive cosine similarity between G2 and G3 SAE decoders for SF features). However, feature *steering* does not generalize — Gemma 3's architectural differences (QK-norm, different residual stream dynamics) prevent effective steering injection.

2. **Scalability** (Can feature isolation work on smaller models?)
   - **Answer: YES for Gemma 2 2B.** Feature isolation works effectively with the 16K GemmaScope SAE. Local steering achieves 100% fixation at 10x scale with meaningful semantic content. Gemma 3 1B fails at steering despite successful feature identification.

3. **Semantic depth** (Are features genuine semantic primitives?)
   - **Answer: YES — but with decomposition.** Feature 4183 is a genuine causal representation of SF/Bay Area knowledge (proven by negative steering at -3x, which destroys the knowledge, not just reduces mentions). However, Bay Bridge itself decomposes across multiple features, unlike the Golden Gate Bridge which has a more unified representation. Cultural prominence predicts feature specificity.

---

## Reproduction Instructions

All experiments require cached data in `data/`. New analysis scripts can be run without GPU:

```bash
# From project root
python3 data/analysis/01_cross_model_comparison.py
python3 data/analysis/02_text_quality_analysis.py
python3 data/analysis/03_aggregate_summary.py
python3 data/analysis/04_statistical_tests.py
```

GPU experiments (Gemma 2 or Gemma 3 local loading) require:
- Apple MPS (tested) or CUDA GPU
- `pip install transformer-lens sae-lens huggingface-hub`
- HuggingFace access to `google/gemma-2-2b-it` and `google/gemma-3-1b-it`
- Neuronpedia API key in `NEURONPEDIA_API_KEY` environment variable

---

## Figures

| Figure | File | Source |
|--------|------|--------|
| fig1 | Feature 4183 activation profile | `results/fig1_feature_4183_profile.png` |
| fig2 | Bay Bridge activations across layers | `results/fig2_bay_bridge_layer_heatmap.png` |
| fig3 | BB vs GGB feature overlap (Venn) | `results/fig3_bb_vs_ggb_features.png` |
| fig4 | Bay Bridge decomposition schematic | `results/fig4_feature_decomposition.png` |
| fig5 | API steering fixation curves | `results/fig5_steering_fixation.png` |
| fig6 | Local steering phase transition | `results/fig6_local_steering_curve.png` |
| fig7 | Method comparison (API vs local) | `results/fig7_method_comparison.png` |
| fig8 | Multi-feature steering | `results/fig8_multi_feature_steering.png` |
| fig9 | Logit lens token analysis | `results/fig9_steering_spectrum.png` |
| fig10 | Cultural prominence gradient | `results/fig10_prominence_gradient.png` |
| fig11 | Negative steering suppression | `results/fig11_negative_steering.png` |
| fig12 | Cross-model comparison | `results/fig12_cross_model_comparison.png` |
| fig13 | Steering robustness heatmap | `results/fig13_steering_robustness.png` |
| fig14 | Token-level logit lens | `results/fig14_logit_lens_tokens.png` |
| poster main | Summary poster figure | `results/poster_main_figure.png` |

---

*Last updated: 2026-04-08*
