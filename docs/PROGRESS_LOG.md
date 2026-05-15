# Bay Bridge Clod — Progress Log

**STAT 298 (AI Interpretability) | UC Berkeley, Spring 2026**
**Team:** Jeremy Vale, Edward Fraser, Arul Murugan

---

## Prior Work: March 21–26, 2026

### Commit History

| Date | Commit | Description |
|------|--------|-------------|
| 2026-03-21 | `3423bf9` | Initial complete project — 30 experiments, 29 data files, 14 figures, 3 notebooks, 2 source modules, research summary |
| 2026-03-21 | `b21cb8c` | Bug fixes: source modules, notebooks, research summary accuracy corrections |
| 2026-03-21 | `41d3cda` | Add README.md, LICENSE, poster figures, statistical analysis, Gemma 3 steering retry (`g3_09`), 262K SAE scan (`g3_10`), cross-model RSA (`novel_08`) |
| 2026-03-26 | `a048ae2` | Major refactor: Gemma 3 support, `src/experiment_utils.py` with `ModelConfig` system, canonical keyword lists in `src/keyword_utils.py`, re-ran all 35 experiments, regenerated 16 figures |
| 2026-03-26 | `1f20e5f` | Fix stale claims (5× fixation rate is 80% not 60%), remove duplicate `_detect_device()`, fix `JSONDecodeError` in data loading, export constants from `src/__init__.py` |

### Repo State at Session Start (main, `1f20e5f`)

**Source modules (`src/`):**
- `src/experiment_utils.py` — device detection, API key loading, reproducibility seeds, JSON saving
- `src/keyword_utils.py` — canonical fixation keyword lists (versioned), fixation rate counting
- `src/feature_analysis.py` — `ModelManager`, `FeatureDiscovery`, `FeatureSteering`, plotting helpers
- `src/neuronpedia_client.py` — Neuronpedia REST API wrapper with retry/backoff logic
- `src/__init__.py` — re-exports all public symbols

**Experiment scripts (`experiments/`):**
- Core Gemma 2 2B: `01_explanation_search.py` through `13_updated_figures.py`, `final_figures.py`
- Gemma 3 1B cross-model: `g3_01_api_test.py` through `g3_10_262k_scan.py`
- Novel analyses: `novel_01_feature_arithmetic.py` through `novel_08_cross_model_similarity.py`
- Supporting: `stats_analysis.py`, `poster_figure.py`, `steering_quick_reparse.py`

**Data (`data/`):** 31 JSON files, ~210 MB total. Includes activation scans, steering results, and cross-model comparison data for both Gemma 2 2B and Gemma 3 1B.

**Figures (`results/`):** 14 publication figures (`fig1_feature_4183_profile.png` through `fig14_logit_lens_tokens.png`) plus `poster_main_figure.png` and `poster_summary_figure.png`.

**Documentation (`docs/`):**
- `docs/research_summary.md` — Full research write-up with all tables (1–13), methods, results, statistical caveats, and discussion.

**Notebooks (`notebooks/`):** `01_feature_discovery.ipynb`, `02_feature_steering.ipynb`, `03_evaluation.ipynb`.

---

## Session: March 31, 2026

All work from this session was developed in isolated git worktrees (Claude Code feature branches) and has not yet been merged to `main`. Each subsection identifies the branch(es) where the work lives.

---

### Phase 1: Repo Polish

Five parallel workstreams to formalize the repo for public presentation and external readers. Each ran in a separate worktree.

#### MASTER_PLAN.md (branch: `claude/dazzling-raman`)

Created a top-level planning document auditing the full project state as of March 31 and laying out the remaining work through the poster deadline (May 11–15, 2026). Key contents:

- **Current state assessment:** Inventory of all 36 experiment scripts, 31 data files, 16 figures, and 3 docs. Identified weak spots: README TL;DR overstates the main result (keyword-dense repetition vs. coherent themed text), n=5 sample sizes on key claims, four overlapping figure generation scripts, figures missing error bars.
- **Figure-by-figure improvement recommendations:** All 16 figures reviewed with specific recommendations (error bars, annotations, perceptual colormaps, area-proportional Venn diagrams).
- **Narrative precision tasks:** README and `docs/research_summary.md` need to clearly distinguish "feature steering generalizes" from "achieves coherent fixation analogous to Golden Gate Claude."
- **Roadmap through poster:** Adaptive steering experiments, stats formalization, poster design pass, writeup finalization.

#### Publication-quality figures (branch: `claude/xenodochial-morse`)

Regenerated all core figures at higher DPI with publication-standard formatting. Results live in `results/polished/` within that branch. The 15 polished figures:

| Filename | Description |
|----------|-------------|
| `fig01_pipeline_overview.png` | End-to-end experimental pipeline diagram |
| `fig02_feature4183_profile.png` | Feature 4183 activation profile across 25 sentences (with error bars) |
| `fig03_token_activation_heatmap.png` | Per-token activation heatmap across all 26 layers |
| `fig04_steering_dose_response.png` | API fixation rate vs. steering strength curve |
| `fig05_cross_model_steering_comparison.png` | Gemma 2 2B vs. Gemma 3 1B steering comparison |
| `fig06_high_strength_steering.png` | High-strength completion endpoint results (up to 800) |
| `fig07_negative_steering.png` | Negative steering SF knowledge suppression |
| `fig08_prominence_gradient.png` | Cultural prominence gradient (3-tier taxonomy) |
| `fig09_logit_lens.png` | Logit lens token projection analysis |
| `fig10_rdm_cross_model.png` | Representational dissimilarity matrix, cross-model |
| `fig11_statistical_summary.png` | Statistical test summary with effect sizes |
| `fig12_bb_vs_ggb_comparison.png` | Bay Bridge vs. Golden Gate Bridge feature comparison |
| `fig13_it_vs_pt_resistance.png` | IT vs. PT model resistance at 5× and 10× scales |
| `fig14_summary_dashboard.png` | Summary dashboard of all key metrics |
| `fig15_example_responses.png` | Example steered vs. unsteered response excerpts |

#### docs/WRITEUP.md (branch: `claude/dreamy-jennings`)

Full research narrative written from scratch as a complement to the more technical `docs/research_summary.md`. Structured for a general AI interpretability audience: introduction, SAE feature steering background, methods, results section covering all six core findings, cultural prominence gradient discussion, Gemma 3 failure mode analysis (six candidate explanations enumerated), and implications for alignment. Includes uncertainty framing throughout and a section documenting the adaptive steering null result as a finding.

#### Statistical analysis scripts (branch: `claude/nice-taussig`)

Four new standalone analysis scripts in `data/analysis/`, each with a corresponding output JSON:

| Script | Output | Description |
|--------|--------|-------------|
| `01_cross_model_comparison.py` | `cross_model_comparison.json` | Formal Gemma 2 vs. Gemma 3 steering gap tests (Fisher's exact, Mann-Whitney U) |
| `02_text_quality_analysis.py` | `text_quality_analysis.json` | Type-token ratio analysis across steering conditions |
| `03_aggregate_summary.py` | `aggregate_summary.json` | Full summary table: all experiments, fixation rates, p-values, effect sizes |
| `04_statistical_tests.py` | `statistical_tests.json` | All 9 formal hypothesis tests with Cohen's h and Clopper-Pearson CIs |

Key results from `statistical_tests.json`:

| Test | p-value | Significant | Effect Size |
|------|---------|-------------|-------------|
| Fixation 5× vs 0× (Fisher) | 0.0238 | YES | h=2.21 (large) |
| Fixation 10× vs 0× (Fisher) | 0.0040 | YES | h=3.14 (large) |
| IT vs PT resistance @5× (Fisher) | 0.0023 | YES | h=2.37 (large) |
| BB vs GGB activations (Mann-Whitney) | 0.5476 | no | r=0.28 |
| Non-monotonicity 50 vs 100 (Fisher) | 1.0000 | no | — |
| Feature arithmetic 0/70 (binomial) | 1.0000 | no | 0/70=0% |
| Negative steering @-3× (Mann-Whitney) | 0.0036 | YES | r=−1.00 |
| Gemma 2 vs Gemma 3 pooled (Fisher) | <0.0001 | YES | h=1.91 (large) |
| Dose-response all scales (Kruskal-Wallis) | 0.0001 | YES | H=27.0 |

Also added `EXPERIMENT_LOG.md` in `claude/nice-taussig` — a chronological log of all 35+ experiments with script names, data file locations, methods, and key findings. Allows the team to trace any result back to its exact experimental conditions.

#### CONTRIBUTING.md and code documentation (branch: `claude/tender-jemison`)

Created `CONTRIBUTING.md` covering: development environment setup, experiment naming conventions (`XX_description.py` for core, `g3_XX_` for Gemma 3, `novel_XX_` for novel analyses), how to add new experiments and register them in the experiment log, coding standards (always import from `src/` rather than duplicating logic), and figure generation workflow.

Code documentation added to all four `src/` modules and to three steering experiment scripts (`experiments/10_local_steering.py`, `experiments/novel_05_multi_layer_steering.py`, `experiments/novel_06_steering_robustness.py`), explaining the TransformerLens hook mechanism and the steering vector injection math.

---

### Phase 2: Adaptive Steering Development

The flat-scale steering used in prior experiments (constant multiplier at every token) achieves 80% fixation at 5× and 100% at 10×, but the 10× output degenerates to repetitive token lists ("SF SF SF Oakland Oakland Berkeley...") with no semantic coherence. The goal of this phase was to design a smarter per-token steering schedule producing fixation more analogous to Anthropic's Golden Gate Claude result (coherent, themed conversation).

Three scripts were developed in separate worktrees.

#### `experiments/novel_09_adaptive_steering_v2.py` (branches: `claude/modest-shockley`, `claude/stupefied-merkle`)

Core adaptive steering script implementing 7 improvements over the flat baseline:

1. **Sigmoid ramp** — Steering strength follows an S-curve over the first ~15 tokens rather than applying full scale immediately, allowing the model to establish context.

2. **Sustained spike hold (5 tokens)** — When a self-activation event is detected (pre-activation measurement above threshold), the spike scale is held for a minimum of 5 tokens before decay begins. Prevents premature release during multi-subword token sequences.

3. **Word-boundary-aware release** — Hold countdown decrements only at word boundaries (SentencePiece `▁` prefix tokens). Prevents mid-word steering changes that caused the "Sono → Sono Marin Marin" artifact in flat-scale runs.

4. **Exponential decay cooldown** — After a spike, scale decays exponentially (τ ≈ 10 tokens) rather than a hard step-drop back to baseline.

5. **Pre-steering activation measurement** — Before each forward pass, the script passes the current hidden state through the SAE encoder to measure feature 4183's current activation. If it exceeds a threshold (10% of maximum observed), the spike is triggered. If not, ramp stays at baseline.

6. **Temperature coupling** — Generation temperature is reduced (toward 0.3) proportionally when steering is at high scale, relaxed (toward 0.7) during cooldown, to maintain coherence under high-magnitude injection.

7. **Safety valve** — Forces exit from spike-hold phase after 3× the minimum hold tokens if no word boundary is detected, guarding against tokenizer edge cases.

Compares 4 configs (A: linear ramp approximating original; B/C/D: sigmoid ramp at 7×, 9×, 10× spike scale respectively).
- **Target:** Feature 4183, Layer 20, Gemma 2 2B-IT
- **Output:** `data/adaptive_steering_v2_results.json`

#### `experiments/novel_09a_retuned_scales.py` (branch: `claude/hopeful-lumiere`)

Variant keeping the same adaptive logic but dramatically lowering scales to find the minimum viable spike:
- ramp_scale_factor: 0.3–1.0× (was 4–6×)
- spike_multiplier: 3–5× ramp_scale (was 7–15×)
- cooldown_floor_factor: 0.2–0.5× (was 2–4×)

Also adds a safety valve on residual stream norm (exits if norm exceeds 3.5× the prefill baseline).
- **Output:** `data/novel_09a_adaptive_steering_retuned.json`

#### `experiments/novel_09b_layer21_steering.py` (branch: `claude/laughing-goodall`)

Variant correcting a layer bug discovered in Run 2: steers at **layer 21** (the canonical hook point for feature 4183 in GemmaScope) rather than layer 20. Also adds a multi-feature Config D combining feature 4183 (SF landmarks) with feature 275 ("Bay" lexical feature) at 0.5 weight.

4 configs: Conservative (0.5×/3× spike), Moderate (1.0×/5×), Aggressive (1.5×/7×), Multi-feature (Moderate + secondary feature 275).
- **Output:** `data/adaptive_steering_layer21_results.json`

---

### Phase 3: Experiment Results

All three adaptive steering scripts were run.

#### Run 1 — `novel_09_adaptive_steering_v2.py` (layer 20, high scales)

- **Fixation rates:** 0% at all configs (A/B/C/D), n=5 prompts each
- **Root cause:** Feature 4183 never triggered the self-activation spike. `pre_act` measured `0.000` at every token throughout every generation. Without the trigger condition being satisfied, steering remained at the sigmoid ramp baseline (effectively ~1× max_act), producing normal unsteered output.
- **Degenerate repetition confirmed:** When the spike was forced manually (bypassing the trigger), degenerate repetition at 10×+ reappeared as in prior flat-scale experiments.

#### Run 2 — `novel_09a_retuned_scales.py` (layer 20, retuned scales)

- **Fixation rates:** 0% across all scale variants
- **Wrong feature finding:** Confirmed that layer 20 with the non-canonical SAE (`gemma-scope-2b-pt-res`, `layer_20/width_16k/average_l0_71`) is steering a different feature — one that activates on the function word "of" rather than SF content. The canonical SAE for feature 4183 at layer 20 is `gemma-scope-2b-pt-res-canonical / layer_20/width_16k/canonical`.
- **MPS instability:** At 0× (no steering), baseline generation produced gibberish. Likely a MPS numerical instability in the script's model loading configuration. Prior successful experiments (`novel_05`, `novel_06`) may use different precision or hook registration order. Needs diagnosis.

#### Run 3 — `novel_09b_layer21_steering.py` (layer 21, canonical SAE)

- **Fixation rates:** 0% at all configs, all scales
- **Pre-activation:** `pre_act = 0.000` at every generation step, for every prompt, at every scale. Feature 4183 never self-activates during autoregressive generation, regardless of how much decoder vector has been injected.
- **Output quality:** Coherent and effectively unsteered at all scales — the sigmoid ramp/decay system ran but none of its trigger conditions were ever met.

---

### Key Finding: SAE Decoder Injection ≠ Encoder Re-activation

The core failure of all three adaptive steering runs is architectural:

1. We inject the feature 4183 decoder vector into `blocks.21.hook_resid_post`.
2. On the *next* forward pass, we measure `pre_act` by passing the perturbed residual stream through the SAE encoder.
3. The SAE encoder does *not* re-activate feature 4183 from this injection. The encoder and decoder are not strict inverses — especially at the out-of-distribution magnitudes used in steering. The injected vector lies in a direction the encoder was never trained to map back to a high activation.
4. Without re-activation, the spike trigger condition is never met. The adaptive schedule never escalates beyond the baseline ramp.

This contrasts with the original flat-scale experiments (`experiments/novel_05_multi_layer_steering.py`, `experiments/novel_06_steering_robustness.py`, `experiments/10_local_steering.py`), which worked precisely because they bypass this: a constant multiplier is applied at every token unconditionally, without relying on self-activation. The fixation they produce is real (80–100%), but the output degenerates at 10×+.

**This is a positive finding:** SAE feature self-activation does not persist through autoregressive generation via decoder injection. A feature's activation in the residual stream during normal inference is a product of the model's computation, not something that can be stably "locked in" by injecting the decoder direction. This has implications for the design of steering interventions: clamping (setting the SAE's internal activation coefficient directly, as used in Anthropic's implementation) is fundamentally different from additive injection.

---

## Next Steps

### 1. Alternative trigger strategies for adaptive steering

The self-activation trigger doesn't work, but the adaptive schedule idea remains sound. Options:

- **Token-count-based triggers** — Spike every N tokens (e.g., every 15) regardless of measured activation. Preserves sigmoid ramp and exponential decay without relying on self-activation.
- **Semantic detection triggers** — Spike only if recent decoded tokens do not contain SF-related content (avoid over-injection when fixation is already happening).
- **Constant low-level + periodic boost** — Continuous baseline at 1.5× throughout, with periodic boosts to 5× every K tokens. The 1.5× baseline may establish context without degeneration; boosts push fixation over threshold.

### 2. Fix the "Sono" / Italian artifact

Word-boundary-aware hold is implemented in `novel_09b` but untested with a working trigger. The "Sono Marin Marin..." artifact from flat-scale runs stems from the steering activating mid-word, causing the model to generate an Italian token ("sono" = "I am"). Fix options:
- **Multi-token completion detection** — Delay steering application to the next word boundary by tracking whether the last generated token ends with whitespace/punctuation.
- **Embedding-level injection** — Inject earlier in the residual stream (embedding layer or layer 0–5) before multilingual token distributions are established.

### 3. Multi-feature compositional steering

Bay Bridge concept decomposes into bay-lexical (L21:275), bridge-semantic (L21:11332), and SF-context (L21:4183). Test:
- Steer all three simultaneously at 2× each rather than 4183 alone at 5×.
- Steer with the synthetic `bay + bridge - sf_landmarks` arithmetic vector to probe for Bay Bridge–specific fixation.
- Test at 65K dictionary width, where the decomposition is cleaner.

### 4. Diagnose baseline gibberish (MPS numerical instability)

Run 2 showed gibberish even at 0× steering. Diagnosis path:
- Compare float32 vs. bfloat16 inference on the same prompt.
- Run on CPU to isolate MPS-specific issues.
- Load the model in a minimal test script (no SAE, no hook) to confirm baseline correctness.
- Compare hook registration in `novel_09a` vs. `novel_05` (which worked) line by line.

### 5. Writeup and poster integration

- Add a short subsection documenting the adaptive steering null result as a finding about SAE feature behavior during autoregressive generation.
- Compare explicitly with Anthropic's clamping approach — explain why clamping works (forces activation regardless of encoder output) and why it was unavailable in our setup.
- Add adaptive steering rows to the main steering comparison table in `docs/research_summary.md`.
- Merge all Phase 1 and Phase 2 branches to main before the poster (May 11–15, 2026).

---

## Open Questions

| Question | Status | Priority |
|----------|--------|----------|
| Can token-count-triggered adaptive steering produce coherent fixation? | Not tested | High |
| Is multi-feature compositional steering effective for Bay Bridge fixation? | Not tested | High |
| What causes MPS gibberish in Run 2 (`novel_09a`)? | Undiagnosed | Medium |
| Can the synthetic `bay + bridge` arithmetic vector steer for BB specifically? | Not tested | Medium |
| Does clamping (vs. injection) fix the self-activation problem on open models? | Not tested | Low |
| Would Gemma 3 respond to clamping even if injection fails? | Speculative | Low |

---

## Branch Status (as of 2026-03-31)

All worktrees branch from `1f20e5f`. None have been merged to main.

| Branch | Contents | Status |
|--------|----------|--------|
| `claude/dazzling-raman` | `MASTER_PLAN.md` | Pending PR |
| `claude/xenodochial-morse` | `results/polished/` (15 figures) | Pending PR |
| `claude/dreamy-jennings` | `docs/WRITEUP.md` | Pending PR |
| `claude/nice-taussig` | `data/analysis/` (4 scripts + JSONs), `EXPERIMENT_LOG.md` | Pending PR |
| `claude/tender-jemison` | `CONTRIBUTING.md`, src/ docstrings, experiment comments | Pending PR |
| `claude/modest-shockley` | `experiments/novel_09_adaptive_steering_v2.py` | Pending PR |
| `claude/hopeful-lumiere` | `experiments/novel_09a_retuned_scales.py` | Pending PR |
| `claude/laughing-goodall` | `experiments/novel_09b_layer21_steering.py` | Pending PR |
| `claude/focused-einstein` | `docs/PROGRESS_LOG.md` (earlier draft) | Pending PR |

---

*Last updated: 2026-03-31*
