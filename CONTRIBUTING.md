# Contributing to Bay Bridge Clod

This document is for collaborators joining the project or anyone who wants to understand how the codebase is organized and how to run experiments.

---

## Table of Contents

1. [Project structure](#project-structure)
2. [Environment setup](#environment-setup)
3. [Running experiments](#running-experiments)
4. [Generating figures](#generating-figures)
5. [Using the notebooks](#using-the-notebooks)
6. [Running tests](#running-tests)
7. [Code conventions](#code-conventions)
8. [Adding new experiments](#adding-new-experiments)

---

## Project structure

```
bay-bridge-clod/
├── src/                        # Reusable library code — import from here
│   ├── __init__.py             # Re-exports everything public
│   ├── experiment_utils.py     # Device detection, API key loading, seeds, JSON saving
│   ├── feature_analysis.py     # ModelManager, FeatureDiscovery, FeatureSteering, plots
│   ├── keyword_utils.py        # Canonical keyword lists and fixation-rate counting
│   ├── neuronpedia_client.py   # Neuronpedia REST API wrapper (search, steer, inference)
│   └── steering_utils.py       # Shared response extraction, summaries, local steering helper
│
├── experiments/                # One-off scripts for each experiment
│   ├── 01_*.py … 13_*.py      # Core Gemma 2 2B experiments, run in order
│   ├── final_figures.py        # Regenerates all 14 publication figures from data/
│   ├── g3_01_*.py … g3_10_*.py # Gemma 3 1B cross-model experiments
│   ├── novel_01_*.py … novel_08_*.py # Novel analyses (arithmetic, logit lens, robustness…)
│   ├── poster_figure.py        # Poster layout figure
│   └── stats_analysis.py       # Statistical summaries and confidence intervals
│
├── notebooks/                  # Interactive walkthroughs of the full pipeline
│   ├── 01_feature_discovery.ipynb
│   ├── 02_feature_steering.ipynb
│   └── 03_evaluation.ipynb
│
├── data/                       # Cached experiment outputs (JSON) — tracked in git
├── results/                    # Generated figures (PNG) — tracked in git
├── tests/                      # Lightweight unittest coverage for shared utilities
├── docs/
│   └── research_summary.md     # Full write-up with tables, confidence intervals, methods
├── requirements.txt            # Minimum version pins for pip
├── requirements-lock.txt       # Exact locked versions for reproducibility
└── .env.example                # Template for API keys — copy to .env and fill in
```

### Key design decisions

- **`src/` is the single source of truth** for shared logic. Experiment scripts and notebooks import from `src/` rather than duplicating code.
- **`data/` and `results/` are committed to git.** They are small (≈19 MB compressed) and contain the experiment outputs needed to regenerate figures without re-running inference.
- **Experiment scripts are self-contained** — each can be run with `python experiments/<name>.py` from the project root. They save their outputs to `data/`.
- **Canonical shared paths matter.** New API steering scripts should go through `src.neuronpedia_client` and `src.steering_utils`; new local steering scripts should reuse `src.feature_analysis` or `src.steering_utils` instead of hand-rolling hook logic.

---

## Environment setup

### Prerequisites

| Requirement | Details |
|-------------|---------|
| Python | 3.10+ (tested on 3.12) |
| RAM | ≥8 GB for Gemma 2 2B; ≥4 GB for Gemma 3 1B |
| GPU/MPS | Apple Silicon MPS or CUDA recommended; CPU works but is slow |
| Neuronpedia account | Free — get an API key at https://www.neuronpedia.org/account |
| HuggingFace account | Optional — needed only if models require a gated access token |

### Step-by-step

```bash
# 1. Clone the repo
git clone https://github.com/arulmabr/bay-bridge-clod.git
cd bay-bridge-clod

# 2. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3a. Install with minimum version pins (recommended for development)
pip install -r requirements.txt

# 3b. OR install exact locked versions (for bit-for-bit reproducibility)
pip install -r requirements-lock.txt

# 4. Set up API keys
cp .env.example .env
# Open .env and fill in NEURONPEDIA_API_KEY (required for API experiments)
# and optionally HF_TOKEN (for gated HuggingFace models)
```

### Verifying the setup

```python
# Quick smoke test — run from the project root
python - <<'EOF'
import torch
from src import NeuronpediaClient, detect_device

print(f"Device: {detect_device()}")
print(f"PyTorch: {torch.__version__}")

client = NeuronpediaClient()
print(f"Neuronpedia client: {client}")
EOF
```

If `detect_device()` returns `"cpu"` and you have an Apple Silicon Mac, make sure PyTorch was installed with MPS support (`torch.backends.mps.is_available()` should return `True` with PyTorch ≥ 2.0).

---

## Running experiments

All experiment scripts are run from the **project root** (not from inside `experiments/`):

```bash
python experiments/<script_name>.py
```

This matters because scripts resolve paths relative to `PROJECT_ROOT = Path(__file__).resolve().parent.parent`.

### Core experiments — recommended run order

These scripts build on each other's outputs:

| Script | What it does | Output |
|--------|-------------|--------|
| `01_explanation_search.py` | Query Neuronpedia explanation search for 8 semantic queries | `data/explanation_search_results.json` |
| `02_bay_bridge_topk_scan.py` | Top-K feature scan across all 26 layers for Bay Bridge text | `data/bay_bridge_topk_all_layers.json` |
| `03_ggb_topk_scan.py` | Same scan for Golden Gate Bridge (comparison baseline) | `data/ggb_topk_all_layers.json` |
| `04_feature_4183_profiling.py` | Deep activation profile of the SF landmarks feature | `data/feature_4183_activation_profile.json` |
| `05_steering_experiments.py` | API steering via Neuronpedia chat + completion endpoints | `data/steering_results_feature_4183.json` |
| `10_local_steering.py` | Local TransformerLens steering on Gemma 2 2B-IT | `data/local_steering_results.json` |

Scripts 06–09 and 11–13 run supporting analyses (control scans, high-strength steering, 65K resolution scans, figure drafts). They are optional for reproducing the core results.

### Gemma 3 cross-model experiments

```bash
python experiments/g3_01_api_test.py        # Verify API connectivity for Gemma 3
python experiments/g3_05_local_steering.py  # Local steering on Gemma 3 1B-IT
```

### Novel analyses

These are independent of each other and can be run in any order:

```bash
python experiments/novel_03_negative_steering.py    # Negative steering (feature suppression)
python experiments/novel_04_prominence_gradient.py  # Cultural prominence gradient
python experiments/novel_06_steering_robustness.py  # Steering vs. safety instructions
```

---

## Generating figures

All 14 publication figures are generated from data already in `data/` — no re-running inference needed:

```bash
python experiments/final_figures.py
```

Figures are saved to `results/fig1_*.png` … `results/fig14_*.png`.

If you want to regenerate only the figures that depend on data you've just re-collected, run the earlier `12_generate_figures.py` or `13_updated_figures.py` scripts, then `final_figures.py`.

For the poster layout figure:

```bash
python experiments/poster_figure.py
```

---

## Using the notebooks

The three notebooks provide an interactive walkthrough of the full pipeline:

```bash
jupyter notebook notebooks/
```

| Notebook | Purpose |
|----------|---------|
| `01_feature_discovery.ipynb` | Discover and compare SAE features for Bay Bridge vs. Golden Gate Bridge text across all 26 layers |
| `02_feature_steering.ipynb` | Run steering experiments via the Neuronpedia API and via local TransformerLens |
| `03_evaluation.ipynb` | Compute fixation rates, compare features, measure output coherence |

Run them in order — notebooks 02 and 03 optionally load CSV outputs from earlier notebooks.

---

## Running tests

The repo now includes a small `unittest` suite covering keyword counting,
shared result helpers, and package import behavior:

```bash
python -m unittest discover -s tests -v
```

This is intentionally lightweight. It will not exercise GPU inference or API
calls, but it will catch breakage in the shared utility layer that many
experiment scripts depend on.

---

## Code conventions

### Keyword detection

**Always import from `src.keyword_utils`** for fixation rate counting. Do not define ad-hoc keyword lists in experiment scripts or notebooks:

```python
# Correct
from src.keyword_utils import count_fixation_keywords, has_any_keyword, FIXATION_KEYWORDS

count, matched = count_fixation_keywords(text)
fixated = has_any_keyword(text)
```

The canonical 13-keyword list (`FIXATION_KEYWORDS`) and `KEYWORD_LIST_VERSION` are the single source of truth for all reported fixation rates. Changing the keyword list requires bumping `KEYWORD_LIST_VERSION` in `keyword_utils.py` so that saved results carry the correct version tag.

### Experiment utilities

Use `src.experiment_utils` for common boilerplate:

```python
from src.experiment_utils import detect_device, load_api_key, set_reproducibility_seed, save_experiment_results

device = detect_device()                    # cuda > mps > cpu
api_key = load_api_key()                    # reads NEURONPEDIA_API_KEY from env or .env
set_reproducibility_seed(42)               # sets torch/numpy/random seeds
save_experiment_results(data, output_path) # saves JSON with timestamp + keyword version metadata
```

### SAE loading (Gemma 2 vs Gemma 3)

SAE IDs have different formats for the two model families — use the `ModelConfig` objects rather than hard-coding:

```python
from src.feature_analysis import GEMMA_2_2B, GEMMA_3_1B, ModelManager

# Gemma 2 2B
mm = ModelManager(GEMMA_2_2B)
sae = mm.load_sae(layer=21, width="16k")
# sae_id → "layer_21/width_16k/canonical"

# Gemma 3 1B
mm3 = ModelManager(GEMMA_3_1B)
sae3 = mm3.load_sae(layer=17, width="16k")
# sae_id → "layer_17_width_16k_l0_medium"
```

### Result saving

Save experiment results to `data/<descriptive_name>.json`. Include enough metadata to reconstruct what was run:

```python
save_experiment_results(
    {
        "model": "gemma-2-2b-it",
        "feature": 4183,
        "layer": 21,
        "results": [...],
    },
    PROJECT_ROOT / "data" / "my_experiment_results.json",
    generation_params={"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 200},
)
```

### Neuronpedia rate limits

The Neuronpedia API allows approximately 280 requests/minute on a free key. `NeuronpediaClient` enforces a 0.22 s inter-request delay automatically. For bulk scans, consider using `search_bay_bridge_features()` which de-duplicates results across prompts internally.

---

## Adding new experiments

1. Create a new script in `experiments/` following the naming convention:
   - Core Gemma 2 experiments: `14_<name>.py`
   - Gemma 3 experiments: `g3_11_<name>.py`
   - Novel analyses: `novel_09_<name>.py`

2. Add the standard header docstring:

   ```python
   """
   Experiment NN: <Title>
   ======================
   One-paragraph description of what this experiment does and why.

   Inputs:
       data/some_previous_result.json (if the script reads cached data)

   Outputs:
       data/my_new_experiment.json
   """
   ```

3. Import utilities from `src/` instead of redefining them:

   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

   from src.experiment_utils import detect_device, load_api_key, save_experiment_results
   from src.keyword_utils import count_fixation_keywords
   from src.neuronpedia_client import NeuronpediaClient
   ```

4. Save results with `save_experiment_results()` so the metadata (timestamp, keyword list version) is recorded automatically.

5. Update the experiment table in `README.md` if it's a result worth surfacing.
