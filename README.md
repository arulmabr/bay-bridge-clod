# Bay Bridge Clod: Cross-Architecture Feature Steering with Sparse Autoencoders

**STAT 298 -- AI Interpretability | UC Berkeley, Spring 2026**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Gemma 2 2B](https://img.shields.io/badge/model-Gemma%202%202B-green.svg)](https://huggingface.co/google/gemma-2-2b)
[![Gemma 3 1B](https://img.shields.io/badge/model-Gemma%203%201B-green.svg)](https://huggingface.co/google/gemma-3-1b-pt)
[![GemmaScope](https://img.shields.io/badge/SAEs-GemmaScope-orange.svg)](https://www.neuronpedia.org/)

**Demo website:** [goldengateclod.netlify.app](https://goldengateclod.netlify.app/)

---

## TL;DR

- **Feature steering generalizes** from Anthropic's 70B+ Claude to Gemma 2 2B (2B params) -- a 35x model size reduction -- with a 5x activation sweet spot for fixation onset.
- **No unified "Bay Bridge" feature exists** at any SAE resolution tested (16K or 65K). The concept decomposes into bay-lexical, bridge-semantic, and SF-context components, revealing a **cultural prominence gradient** governing feature formation.
- **Negative steering at -3x eliminates all SF knowledge**, proving the causal role of the SF landmarks feature (not merely correlational).
- **Feature steering overrides safety instructions 75% of the time**, with implications for alignment: activation-space interventions bypass RLHF training at sufficient scale.

---

## Paper

For the full research writeup, see **[docs/WRITEUP.md](docs/WRITEUP.md)** — a complete paper-style document covering background, methods, experiments, analysis, and discussion. For a condensed technical summary with all result tables, see [docs/research_summary.md](docs/research_summary.md).

---

## Overview

Anthropic's May 2024 "Golden Gate Claude" demonstrated that clamping a single sparse autoencoder (SAE) feature could induce dramatic behavioral fixation in Claude 3 Sonnet, causing the model to relate every response to the Golden Gate Bridge. This was striking evidence that neural network representations decompose into interpretable, causally efficacious directions.

**Bay Bridge Clod** asks: does this generalize?

We replicate and extend the Golden Gate Claude experiment on open-weight models -- **Gemma 2 2B** and **Gemma 3 1B** -- using Google DeepMind's **GemmaScope** and **GemmaScope 2** SAEs. Instead of targeting the Golden Gate Bridge (a maximally prominent landmark), we target its less famous neighbor: the San Francisco-Oakland Bay Bridge. The Bay Bridge carries 112,000 vehicles daily (vs. the Golden Gate's 40,000), yet receives a fraction of the cultural attention -- making it an ideal probe for the limits of monosemanticity.

Our central finding is that **cultural prominence in training data governs whether a concept gets its own dedicated SAE feature or is decomposed into generic components**. This has direct implications for mechanistic interpretability: not all concepts are equally "findable" in feature space.

---

## Key Findings

| # | Finding | Details |
|---|---------|---------|
| 1 | **Feature steering generalizes to Gemma 2 2B** | SF landmarks feature (L21:4183) achieves 80% fixation at 5x, 100% at 10x via local TransformerLens steering. Sweet spot at ~5x max activation. |
| 2 | **Bay Bridge decomposes into components** | No dedicated Bay Bridge feature at 16K or 65K resolution. Concept represented as superposition of bay-lexical (~2x stronger), bridge-semantic, and SF-context features. |
| 3 | **Cultural prominence predicts feature specificity** | Very high prominence (Eiffel Tower, GGB) = dedicated features. Moderate (Bay Bridge, Brooklyn Bridge) = decomposed. Low (Carquinez, Dumbarton) = subword artifacts only. |
| 4 | **Negative steering proves causal role** | Steering at -3x completely eliminates SF knowledge while preserving general coherence. Model confabulates an entirely different city identity. |
| 5 | **Gemma 3 steering transfer is non-trivial** | 0% fixation at all scales (1x--50x) on Gemma 3 1B, both API and local. Possible causes: QK-norm attention, reduced d_model, feature selection differences. |
| 6 | **Steering overrides safety instructions** | Feature steering overrides explicit counter-instructions in 75% of tests (12/16). IT model resists at 5x but not at 10x. |

> **Note on sample sizes:** Most steering conditions used n=5 responses per scale. Reported percentages (e.g., "80% fixation" = 4/5) have wide confidence intervals. See [docs/research_summary.md](docs/research_summary.md) for full statistical discussion.

---

## Repository Structure

```
bay-bridge-clod/
├── README.md                          # This file
├── CLAUDE.md                          # Project context and development notes
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variable template
├── generate_all_figures.py            # Generate all polished publication figures
├── Bay Bridge Clod - Research Proposal.pdf
│
├── src/                               # Reusable source modules
│   ├── __init__.py
│   ├── experiment_utils.py            # Shared utilities (device detection, API keys, seeds)
│   ├── feature_analysis.py            # Feature discovery and activation profiling
│   ├── keyword_utils.py               # Keyword detection for fixation rate evaluation
│   ├── neuronpedia_client.py          # Neuronpedia API wrapper (search, steer, inference)
│   └── steering_utils.py              # Shared steering parsing, summaries, local hook helper
│
├── experiments/                       # Experiment scripts (numbered by sequence)
│   ├── 01_explanation_search.py       # Neuronpedia explanation search (125 candidates)
│   ├── 02_bay_bridge_topk_scan.py     # Bay Bridge top-K feature scan across all layers
│   ├── 03_ggb_topk_scan.py            # Golden Gate Bridge comparison scan
│   ├── 04_feature_4183_profiling.py   # Deep profiling of SF landmarks feature
│   ├── 05_steering_experiments.py     # API-based steering (chat + completion endpoints)
│   ├── 06_control_topk_scan.py        # Control text baseline scans
│   ├── 07_multi_text_bay_bridge_scan.py # Extended Bay Bridge feature survey
│   ├── 08_high_strength_steering.py   # High-strength API steering (up to 800)
│   ├── 09_multi_feature_steering.py   # Multi-feature combination steering
│   ├── 10_local_steering.py           # Local TransformerLens steering (Gemma 2)
│   ├── 11_65k_feature_scan.py         # 65K dictionary resolution scan
│   ├── 12_generate_figures.py         # Initial figure generation
│   ├── 13_updated_figures.py          # Updated figures with new data
│   ├── final_figures.py               # Publication-quality figures (all 14)
│   ├── g3_01_api_test.py              # Gemma 3: API connectivity test
│   ├── g3_02_local_model_test.py      # Gemma 3: local model loading
│   ├── g3_03_bay_bridge_scan.py       # Gemma 3: Bay Bridge feature scan
│   ├── g3_04_ggb_comparison.py        # Gemma 3: GGB comparison scan
│   ├── g3_05_local_steering.py        # Gemma 3: local TransformerLens steering
│   ├── g3_06_explanation_search.py    # Gemma 3: explanation search
│   ├── g3_07_activation_profiling.py  # Gemma 3: activation profiling
│   ├── g3_08_multi_text_scan.py       # Gemma 3: extended text scan
│   ├── g3_09_steering_retry.py        # Gemma 3: steering retry with alternative features
│   ├── g3_10_262k_scan.py             # Gemma 3: 262K dictionary resolution scan
│   ├── novel_01_feature_arithmetic.py # Feature vector arithmetic experiments
│   ├── novel_01b_feature_arithmetic_v2.py # Feature arithmetic v2
│   ├── novel_02_logit_lens.py         # Logit lens analysis
│   ├── novel_03_negative_steering.py  # Negative steering (feature suppression)
│   ├── novel_04_prominence_gradient.py # Cultural prominence gradient study
│   ├── novel_05_multi_layer_steering.py # Multi-layer steering configurations
│   ├── novel_06_steering_robustness.py # Steering vs. safety instruction robustness
│   ├── novel_07_g3_api_steering.py    # Gemma 3: API steering experiments
│   ├── novel_08_cross_model_similarity.py # Cross-model feature similarity
│   ├── poster_figure.py               # Poster figure generation
│   ├── stats_analysis.py              # Statistical analysis
│   └── steering_quick_reparse.py      # Steering results reprocessing
│
├── notebooks/                         # Interactive Jupyter notebooks
│   ├── 01_feature_discovery.ipynb     # Feature discovery walkthrough
│   ├── 02_feature_steering.ipynb      # Steering experiments walkthrough
│   ├── 03_evaluation.ipynb            # Results analysis and evaluation
│   └── steering_playground.ipynb      # Interactive steering parameter iteration
│
├── data/                              # Cached experiment data (JSON)
│   ├── explanation_search_results.json
│   ├── feature_4183_activation_profile.json
│   ├── bay_bridge_topk_all_layers.json
│   ├── ggb_topk_all_layers.json
│   ├── steering_results_feature_4183.json
│   ├── local_steering_results.json
│   ├── negative_steering_results.json
│   ├── prominence_gradient_results.json
│   ├── gemma3_*.json                  # All Gemma 3 experiment data
│   ├── analysis/                      # Statistical analysis scripts and results
│   │   ├── 01_cross_model_comparison.py
│   │   ├── 02_text_quality_analysis.py
│   │   ├── 03_aggregate_summary.py
│   │   ├── 04_statistical_tests.py
│   │   └── *.json                     # Analysis output data
│   └── ...                            # Additional experiment outputs
│
├── results/                           # Generated figures (see Results Gallery)
│   ├── fig1_feature_4183_profile.png
│   ├── ...
│   ├── fig14_logit_lens_tokens.png
│   └── polished/                      # Publication-quality figures (15 panels)
│       ├── fig01_pipeline_overview.png
│       ├── ...
│       └── fig15_example_responses.png
│
└── docs/
    ├── WRITEUP.md                     # Full paper-style writeup (start here)
    └── research_summary.md            # Technical summary with all result tables
```

---

## Setup

### Prerequisites

- Python 3.10+ (tested with 3.12)
- ~8 GB RAM for Gemma 2 2B inference; ~4 GB for Gemma 3 1B
- Apple Silicon (MPS) or CUDA GPU recommended; CPU will work but slowly
- [Neuronpedia](https://www.neuronpedia.org/) account (free) for API-based experiments

### Installation

```bash
git clone https://github.com/arulmabr/bay-bridge-clod.git
cd bay-bridge-clod

# Create and activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and add your Neuronpedia API key (https://www.neuronpedia.org/account)
# Optionally add HF_TOKEN for gated model access
```

---

## Quick Start

### Interactive exploration (notebooks)

The notebooks provide a guided walkthrough of the full pipeline:

```bash
jupyter notebook notebooks/
```

| Notebook | Description |
|----------|-------------|
| `01_feature_discovery.ipynb` | Discover and profile SAE features for Bay Bridge and Golden Gate Bridge text |
| `02_feature_steering.ipynb` | Run steering experiments via API and local TransformerLens |
| `03_evaluation.ipynb` | Analyze results, compute fixation rates, generate comparison tables |
| `steering_playground.ipynb` | Load model once, then iterate on steering scale/penalty parameters |

### Reproduce key experiments

```bash
# 1. Feature discovery: search Neuronpedia for candidate features
python experiments/01_explanation_search.py

# 2. Profile the SF landmarks feature (L21:4183)
python experiments/04_feature_4183_profiling.py

# 3. Run local steering on Gemma 2 2B-IT (requires ~8 GB RAM)
python experiments/10_local_steering.py

# 4. Run negative steering to test causal role
python experiments/novel_03_negative_steering.py

# 5. Run cultural prominence gradient study
python experiments/novel_04_prominence_gradient.py

# 6. Cross-model: local steering on Gemma 3 1B-IT
python experiments/g3_05_local_steering.py

# 7. Generate all 14 publication figures
python experiments/final_figures.py

# 8. Run statistical analysis scripts
python data/analysis/01_cross_model_comparison.py
python data/analysis/02_text_quality_analysis.py
python data/analysis/03_aggregate_summary.py
python data/analysis/04_statistical_tests.py

# 9. Generate polished publication figures (results/polished/)
python generate_all_figures.py
```

---

## Results Gallery

### Feature Discovery

![Feature 4183 Activation Profile](results/fig1_feature_4183_profile.png)
**Figure 1.** Activation profile of feature 4183 (SF landmarks) across 25 stimulus sentences. Strong selectivity: Bay Bridge = 115, Golden Gate Bridge = 127, SF general = 89, controls = 0.

![Bay Bridge Layer Heatmap](results/fig2_bay_bridge_layer_heatmap.png)
**Figure 2.** Heatmap of Bay Bridge feature activations across layers 0--25. Semantic features concentrate in layers 18--25, with layers 20--22 as the richest zone.

![Bay Bridge vs. GGB Features](results/fig3_bb_vs_ggb_features.png)
**Figure 3.** Venn diagram at layer 20 (65K dictionary): 71 shared features, 59 Bay Bridge-only, 85 GGB-only. Bay Bridge-only features are almost exclusively bay-lexical.

### Feature Decomposition

![Feature Decomposition](results/fig4_feature_decomposition.png)
**Figure 4.** The Bay Bridge concept decomposes into three feature families: bay-lexical (~2x activation strength), bridge-semantic, and SF-context. No unified "Bay Bridge" feature exists.

### Steering Experiments

![Steering Fixation Curves](results/fig5_steering_fixation.png)
**Figure 5.** API steering fixation rates. Base model (completion): 80% at strength 50, 100% at 200+. IT model (chat): only 10% at strength 80. Gemma 3: 0% at all strengths.

![Local Steering Phase Transition](results/fig6_local_steering_curve.png)
**Figure 6.** Local TransformerLens steering on Gemma 2 2B-IT. Phase transition: 0% at 1x, 20% at 3x, 80% at 5x (partial), 100% at 10x+. Gemma 3 1B-IT: 0% at all scales.

![Method Comparison](results/fig7_method_comparison.png)
**Figure 7.** Steering method and robustness comparison. Feature steering overrides explicit counter-instructions 75% of the time. IT model shows more resistance than PT model.

![Multi-Feature Steering](results/fig8_multi_feature_steering.png)
**Figure 8.** Multi-feature steering (features 4183 + 275): 100% fixation but incoherent output. Multi-layer steering comparison shows single-layer injection is superior.

### Analysis

![Steering Spectrum](results/fig9_steering_spectrum.png)
**Figure 9.** Logit lens analysis of feature decoder vectors. Feature 4183 promotes SF geography tokens (Berkeley, Oakland, BART). Bridge features promote multilingual tokens: puente (Spanish), Brucke (German), jembatan (Indonesian).

![Cultural Prominence Gradient](results/fig10_prominence_gradient.png)
**Figure 10.** Feature specificity tracks cultural prominence. High-prominence landmarks (Eiffel Tower, Statue of Liberty) get dedicated features; moderate ones decompose; low-prominence ones produce only subword artifacts.

![Negative Steering](results/fig11_negative_steering.png)
**Figure 11.** Negative steering at -3x eliminates all SF knowledge. The model confabulates a different city identity ("City of Love" on the Atlantic coast) while preserving general coherence.

![Cross-Model Comparison](results/fig12_cross_model_comparison.png)
**Figure 12.** Gemma 2 2B vs. Gemma 3 1B steering comparison. Gemma 3 achieves 0% fixation at all scales tested (1x--50x), both API and local.

![Steering Robustness](results/fig13_steering_robustness.png)
**Figure 13.** Robustness heatmap: steering vs. safety instructions across four adversarial scenarios, two scales (5x, 10x), and two model variants (IT vs. PT).

![Logit Lens Tokens](results/fig14_logit_lens_tokens.png)
**Figure 14.** Token-level logit lens: top promoted and suppressed tokens for each feature decoder vector projected through the unembedding matrix, revealing multilingual bridge representations.

---

## Methods

Our approach combines two complementary pipelines:

### 1. Feature Discovery (Neuronpedia API)

We queried [Neuronpedia](https://www.neuronpedia.org/) with 10 semantic queries across all 26 GemmaScope layers, yielding 125 candidate features. These were profiled against a controlled stimulus set of 25 sentences spanning Bay Bridge, Golden Gate Bridge, SF general, control, and non-SF bridge categories.

### 2. Feature Steering (Local + API)

- **Neuronpedia API:** Steered both instruction-tuned (chat) and base (completion) models at varying strengths using `SIMPLE_ADDITIVE` and `ORTHOGONAL_DECOMP` methods.
- **TransformerLens (local):** Loaded models on Apple Silicon (MPS backend, bfloat16), extracted SAE feature decoder vectors, and injected them as steering vectors at residual stream hook points. This provides full control over steering parameters and supports negative steering.

### 3. Evaluation

- **Fixation rate:** Fraction of responses containing SF-related keywords.
- **Keyword density:** Total keyword matches per response.
- **Type-token ratio (TTR):** Proxy for output coherence and diversity.
- **Qualitative assessment:** Manual evaluation of output grammaticality and semantic content.

For the full paper-style writeup, see [`docs/WRITEUP.md`](docs/WRITEUP.md). For detailed methodological notes and result tables, see [`docs/research_summary.md`](docs/research_summary.md).

---

## Team & Contributors

| Name | Background |
|------|------------|
| [**Jeremy Vale**](https://github.com/jeremy-can-code) | MIMS, UC Berkeley -- Tech market research, AI product management |
| [**Edward Fraser**](https://github.com/ontics) | MIMS, UC Berkeley -- Product management, Human-AI Interaction, AI Safety |
| [**Arul Murugan**](https://github.com/arulmabr) | MIMS, UC Berkeley -- Backend dev, data analytics, ML (co-founded Photon Insights) |

---

## References

1. Templeton, A., et al. (2024). **Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet.** *Anthropic Research*.
2. Bricken, T., et al. (2023). **Towards Monosemanticity: Decomposing Language Models With Dictionary Learning.** *Transformer Circuits Thread*.
3. Lieberum, T., et al. (2024). **Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2.** *Google DeepMind*.
4. Cunningham, H., et al. (2023). **Sparse Autoencoders Find Highly Interpretable Directions in Language Models.** *arXiv:2309.08600*.
5. Nanda, N. & Bloom, J. (2022). **TransformerLens.** [github.com/TransformerLensOrg/TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
6. **Neuronpedia.** (2024). [neuronpedia.org](https://www.neuronpedia.org/)
7. Hubinger, E., et al. (2019). **Risks from Learned Optimization in Advanced Machine Learning Systems.** *arXiv:1906.01820*.
8. Google DeepMind. (2024). **Gemma 2: Open Models Based on Gemini Research.** *Technical Report*.
9. Google DeepMind. (2025). **Gemma 3: Lightweight Open Models for Responsible AI.** *Technical Report*.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
<em>An homage to <a href="https://www.anthropic.com/research/golden-gate-claude">Golden Gate Claude</a> -- but from the other bridge.</em>
</p>
