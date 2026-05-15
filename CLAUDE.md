# Bay Bridge Clod

STAT 298 (AI Interpretability) course project — UC Berkeley, Spring 2026.

## Project Summary

Replicate Anthropic's "Golden Gate Claude" monosemantic feature steering on open-weight, lean models. Instead of Claude 3 Sonnet, we use **Gemma 2 2B** with **GemmaScope SAEs** (16K residual stream dictionaries). The goal is to isolate and amplify a "Bay Bridge feature" to induce lexical fixation, as an homage to the original Golden Gate Bridge study.

The project now includes both **Gemma 2 2B** (original GemmaScope) and **Gemma 3 1B** (GemmaScope 2) for cross-model comparison of feature steering behavior.

## Research Questions

1. **Generalizability:** Do SAE-extracted monosemantic features generalize across model architectures, or are they artifacts of Anthropic's training regime?
2. **Scalability:** Can feature isolation and steering work on smaller, resource-constrained models?
3. **Semantic depth:** Do SAEs extract genuine semantic primitives, or merely statistical surface patterns from high-frequency training data? (Bay Bridge is less culturally prominent than Golden Gate Bridge.)

## Approach

1. **Feature discovery via inference** — Pass Bay Bridge-related text through Gemma-2-2B; identify SAE features activating on "Bay" and "Bridge" tokens across all 26 layers.
2. **Comparison baseline** — Run Golden Gate Bridge text to confirm a dedicated GGB feature exists (confirmed: feature `21-GEMMASCOPE-RES-16K:4183`).
3. **Feature steering** — Use Neuronpedia's Steer tool to clamp candidate features at high activation on Gemma-2-2B-IT; test for lexical fixation with unrelated prompts.
4. **Fallback** — If no unified Bay Bridge feature exists, steer the GGB/SF landmarks feature as validation, then explore multi-feature combinations or larger 131K dictionaries.

## Key Tools & Infrastructure

- **Model (Gemma 2):** Gemma 2 2B (open-weight) / Gemma-2-2B-IT (instruction-tuned variant for steering)
- **SAEs (GemmaScope):** GemmaScope (Google DeepMind) — 16K and 131K residual stream dictionaries
- **Model (Gemma 3):** Gemma 3 1B-PT / Gemma 3 1B-IT
- **SAEs (GemmaScope 2):** 16k, 65k, 262k residual stream SAEs; skip-transcoders; crosscoders
- **SAELens releases:** `gemma-scope-2-1b-pt-res-all`, sae_id format: `layer_{N}_width_16k_l0_medium`
- **GemmaScope 2 curated layers (1B):** 7, 13, 17, 22
- **Platform:** [Neuronpedia](https://www.neuronpedia.org/) — Search via Inference, feature dashboards, Steer tool
- **Libraries:** TransformerLens, SAELens, PyTorch, Hugging Face Transformers

## Team

- **Jeremy Vale** (MIMS) — Tech market research, AI product management background
- **Edward Fraser** (MIMS) — Product management, Human-AI Interaction, AI Safety
- **Arul Murugan** (MIMS) — Backend dev, data analytics, ML (co-founded Photon Insights)

## Deliverables

- **Proposal:** One-page research proposal (submitted March 20, 2026)
- **Poster:** Public presentation during RRR week (May 11-15, 2026)
- **Artifact:** Documented code repository with README (this repo)

## Repo Structure

```
/                       # Root
├── CLAUDE.md           # This file — project context for Claude Code
├── .gitignore
├── notebooks/          # Jupyter notebooks for exploration & experiments
├── experiments/        # Structured experiment scripts and configs
├── src/                # Source code (feature discovery, steering, evaluation)
├── data/               # Activation data, feature logs, experiment results
├── docs/               # Writeup, poster materials
└── results/            # Figures, tables, steering outputs
```

## Development Notes

- Python 3.10+
- Use notebooks for exploratory work; refactor reusable code into `src/`
- Track experiment configurations and results systematically
- Neuronpedia API may have rate limits — cache responses where possible
- **TransformerLens model names:** `google/gemma-3-1b-pt` / `google/gemma-3-1b-it`
- **Gemma 3 1B architecture:** d_model=1152, n_layers=26, d_mlp=6912, d_head=256
- **SAE loading:** `SAE.from_pretrained(release="gemma-scope-2-1b-pt-res-all", sae_id="layer_{N}_width_16k_l0_medium")`
- **Hook name:** `blocks.{N}.hook_resid_post`
- **sae-lens 6.39.0 note:** hook_name may be in `sae.cfg.metadata["hook_name"]` instead of `sae.cfg.hook_name`
- **Keyword detection:** Always import from `src/keyword_utils.py` for fixation rate
  counting. Do NOT define ad-hoc keyword lists in experiment scripts.
- **Experiment utilities:** `src/experiment_utils.py` provides `detect_device()`,
  `load_api_key()`, `set_reproducibility_seed()`, and `save_experiment_results()`.
