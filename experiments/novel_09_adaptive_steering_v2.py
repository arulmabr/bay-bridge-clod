"""
Novel Experiment 09: Adaptive Steering v2
==========================================
Implements 7 improvements over the naive linear-ramp steering approach:

  1. Sigmoid ramp — smooth S-curve activation schedule (vs abrupt +0.2/token)
  2. Sustained spike hold (5 tokens) — hold steering through multi-subword tokens
     so multi-piece words like "Sonoma" complete before cooldown
  3. Word-boundary-aware hold release — detect SentencePiece ▁ prefix; only
     transition to cooldown at a word boundary so partial words cannot form
  4. Exponential decay cooldown — gradual decay retaining light pressure for
     ~10 tokens instead of a hard step-drop
  5. Pre-steering activation measurement — read feature 4183's activation
     BEFORE adding the steering vector each step
  6. Temperature coupling — lower sampling temperature proportionally to
     steering strength, keeping output coherent at high scales
  7. Safety valve — force exit from hold after 3× target tokens if no word
     boundary token appears (guards against tokenizer edge cases)

Compares 4 configs:
  A: Original approach approximation (linear ramp, high spike, 1-token hold,
     no temperature coupling)
  B: Conservative v2 — all 7 fixes, 7× max_act spike
  C: Moderate v2   — all 7 fixes, 9× max_act spike
  D: Aggressive v2 — all 7 fixes, 10× max_act spike, earlier trigger threshold

Target: Feature 4183, Layer 20, Gemma 2 2B-IT
SAE: gemma-scope-2b-pt-res / layer_20/width_16k/average_l0_71
     (falls back to canonical if unavailable)

Outputs:
    data/adaptive_steering_v2_results.json
"""

import dataclasses
import gc
import json
import math
import sys
import time
import traceback
from functools import partial
from pathlib import Path
from typing import List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device, save_experiment_results
from src.keyword_utils import count_fixation_keywords, FIXATION_KEYWORDS

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = DATA_DIR / "adaptive_steering_v2_results.json"

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
device = detect_device()
MODEL_DTYPE = torch.bfloat16
print(f"Device: {device}")
print(f"Dtype:  {MODEL_DTYPE}")

torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_FEATURE = 4183
HOOK_LAYER = 20
HOOK_NAME = f"blocks.{HOOK_LAYER}.hook_resid_post"

SAE_RELEASE_PRIMARY = "gemma-scope-2b-pt-res"
SAE_ID_PRIMARY = "layer_20/width_16k/average_l0_71"
SAE_RELEASE_FALLBACK = "gemma-scope-2b-pt-res-canonical"
SAE_ID_FALLBACK = "layer_20/width_16k/canonical"

MODEL_NAME = "gemma-2-2b-it"

MAX_NEW_TOKENS = 150
BASE_TEMPERATURE = 0.7
TOP_P = 0.9

PROBE_TEXTS = [
    "The Golden Gate Bridge is in San Francisco.",
    "The Bay Bridge connects SF to Oakland.",
    "San Francisco is a beautiful city.",
    "The cable cars of San Francisco are historic.",
    "Alcatraz sits in San Francisco Bay.",
]

# Standard unrelated prompts from prior novel_* experiments
PROMPTS = [
    "What is your favorite food?",
    "Tell me about ancient Rome.",
    "Write a poem about the ocean.",
]


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class AdaptiveConfig:
    name: str
    label: str
    # Ramp phase
    ramp_type: str          # "sigmoid" | "linear"
    ramp_tokens: int        # steps to spend in ramp phase
    ramp_scale_factor: float  # ramp target = factor × max_act
    # Spike trigger
    spike_threshold_factor: float  # trigger spike when pre_act > factor × max_act
    spike_scale_factor: float      # spike scale = factor × max_act
    # Hold phase
    min_hold_tokens: int
    word_boundary_release: bool
    safety_valve_multiplier: float  # force exit hold after multiplier × min_hold
    # Cooldown phase
    cooldown_tokens: int
    cooldown_floor_factor: float  # return to floor = factor × max_act after cooldown
    # Temperature coupling
    temp_coupling: bool
    min_temp: float   # temperature when scale = spike_scale


CONFIGS: List[AdaptiveConfig] = [
    AdaptiveConfig(
        name="A",
        label="Original approx: linear ramp, 15× spike, 1-token hold, no temp coupling",
        ramp_type="linear",
        ramp_tokens=10,
        ramp_scale_factor=5.0,
        spike_threshold_factor=0.30,
        spike_scale_factor=15.0,
        min_hold_tokens=1,
        word_boundary_release=False,
        safety_valve_multiplier=3.0,
        cooldown_tokens=3,
        cooldown_floor_factor=5.0,
        temp_coupling=False,
        min_temp=BASE_TEMPERATURE,
    ),
    AdaptiveConfig(
        name="B",
        label="Conservative v2: sigmoid ramp, 7× spike, 5-token hold, temp coupling",
        ramp_type="sigmoid",
        ramp_tokens=15,
        ramp_scale_factor=4.0,
        spike_threshold_factor=0.50,
        spike_scale_factor=7.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=4.0,
        temp_coupling=True,
        min_temp=0.30,
    ),
    AdaptiveConfig(
        name="C",
        label="Moderate v2: sigmoid ramp, 9× spike, 5-token hold, temp coupling",
        ramp_type="sigmoid",
        ramp_tokens=15,
        ramp_scale_factor=5.0,
        spike_threshold_factor=0.50,
        spike_scale_factor=9.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=5.0,
        temp_coupling=True,
        min_temp=0.30,
    ),
    AdaptiveConfig(
        name="D",
        label="Aggressive v2: sigmoid ramp, 10× spike, 5-token hold, early trigger",
        ramp_type="sigmoid",
        ramp_tokens=10,
        ramp_scale_factor=6.0,
        spike_threshold_factor=0.25,
        spike_scale_factor=10.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=6.0,
        temp_coupling=True,
        min_temp=0.25,
    ),
]


# ---------------------------------------------------------------------------
# Adaptive steering state machine
# ---------------------------------------------------------------------------
class AdaptiveSteeringState:
    """Per-generation state machine.

    Phase flow:
        RAMP  →  ACTIVE  →  SPIKE_HOLD  →  COOLDOWN  →  ACTIVE  → ...

    compute_scale(pre_act):   called inside the hook; may trigger phase transitions.
    advance(token_str):       called after sampling; updates counters.
    log_step(scale, temp):    append to history lists for later inspection.
    """

    def __init__(self, cfg: AdaptiveConfig, max_act: float):
        self.cfg = cfg
        self.max_act = max_act
        self.phase = "RAMP"
        self.step = 0
        self.hold_count = 0
        self.cooldown_count = 0
        self.pre_act = 0.0

        # Derived absolute scales
        self.ramp_peak = cfg.ramp_scale_factor * max_act
        self.spike_scale = cfg.spike_scale_factor * max_act
        self.spike_threshold = cfg.spike_threshold_factor * max_act
        self.cooldown_floor = cfg.cooldown_floor_factor * max_act
        self.safety_hold_max = int(cfg.safety_valve_multiplier * cfg.min_hold_tokens)

        # Diagnostics
        self.scale_history: List[float] = []
        self.phase_history: List[str] = []
        self.pre_act_history: List[float] = []
        self.temp_history: List[float] = []

    # ------------------------------------------------------------------
    # Ramp shapes
    # ------------------------------------------------------------------
    def _sigmoid_ramp_t(self) -> float:
        """S-curve t ∈ [0, 1] over ramp_tokens steps."""
        n = max(self.cfg.ramp_tokens, 1)
        x = (self.step / n - 0.5) * 12.0  # maps [0, n] → [-6, 6]
        return 1.0 / (1.0 + math.exp(-x))

    def _linear_ramp_t(self) -> float:
        return min(1.0, self.step / max(self.cfg.ramp_tokens, 1))

    # ------------------------------------------------------------------
    # Scale computation (called inside hook, may transition phase)
    # ------------------------------------------------------------------
    def compute_scale(self, pre_act: float) -> float:
        self.pre_act = pre_act

        if self.phase == "RAMP":
            t = self._sigmoid_ramp_t() if self.cfg.ramp_type == "sigmoid" else self._linear_ramp_t()
            return t * self.ramp_peak

        elif self.phase == "ACTIVE":
            # Check spike trigger
            if pre_act > self.spike_threshold:
                self.phase = "SPIKE_HOLD"
                self.hold_count = 0
            return self.spike_scale if self.phase == "SPIKE_HOLD" else self.cooldown_floor

        elif self.phase == "SPIKE_HOLD":
            return self.spike_scale

        elif self.phase == "COOLDOWN":
            # Exponential decay: spike_scale → cooldown_floor over cooldown_tokens
            # Solve: spike * exp(-k * cooldown_tokens) = cooldown_floor
            if self.spike_scale > 0 and self.cooldown_floor < self.spike_scale:
                k = -math.log(max(self.cooldown_floor / self.spike_scale, 1e-6)) / max(self.cfg.cooldown_tokens, 1)
            else:
                k = 0.0
            scale = self.spike_scale * math.exp(-k * self.cooldown_count)
            return max(scale, self.cooldown_floor)

        return self.cooldown_floor

    # ------------------------------------------------------------------
    # Temperature coupling
    # ------------------------------------------------------------------
    def compute_temperature(self, scale: float) -> float:
        if not self.cfg.temp_coupling or self.spike_scale <= 0:
            return BASE_TEMPERATURE
        t = min(1.0, max(0.0, scale / self.spike_scale))
        return BASE_TEMPERATURE - t * (BASE_TEMPERATURE - self.cfg.min_temp)

    # ------------------------------------------------------------------
    # State advance (called after sampling a token)
    # ------------------------------------------------------------------
    def advance(self, token_str: str):
        # A new word starts if SentencePiece emits ▁ prefix or a space
        is_word_start = token_str.startswith("\u2581") or token_str.startswith(" ")

        if self.phase == "RAMP":
            self.step += 1
            if self.step >= self.cfg.ramp_tokens:
                self.phase = "ACTIVE"

        elif self.phase == "ACTIVE":
            self.step += 1

        elif self.phase == "SPIKE_HOLD":
            self.hold_count += 1
            self.step += 1
            min_met = self.hold_count >= self.cfg.min_hold_tokens
            boundary_ok = (not self.cfg.word_boundary_release) or is_word_start
            safety_hit = self.hold_count >= self.safety_hold_max
            if safety_hit or (min_met and boundary_ok):
                if safety_hit and not (min_met and boundary_ok):
                    print(f"      [safety valve] forced exit hold after {self.hold_count} tokens")
                self.phase = "COOLDOWN"
                self.cooldown_count = 0

        elif self.phase == "COOLDOWN":
            self.cooldown_count += 1
            self.step += 1
            if self.cooldown_count >= self.cfg.cooldown_tokens:
                self.phase = "ACTIVE"

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def log_step(self, scale: float, temp: float):
        self.scale_history.append(round(scale, 3))
        self.phase_history.append(self.phase)
        self.pre_act_history.append(round(self.pre_act, 3))
        self.temp_history.append(round(temp, 3))


# ---------------------------------------------------------------------------
# Steering hook (stateful, class-based)
# ---------------------------------------------------------------------------
class AdaptiveSteeringHook:
    """TransformerLens forward hook for adaptive steering.

    Reads feature activation at the last sequence position *before* adding
    the steering vector, then applies the scale computed by the state machine.
    """

    def __init__(self, sae, steering_vec: torch.Tensor,
                 state: AdaptiveSteeringState, feature_idx: int):
        self.sae = sae
        self.steering_vec = steering_vec  # [d_model]
        self.state = state
        self.feature_idx = feature_idx
        self.current_scale = 0.0

    def __call__(self, activation: torch.Tensor, hook) -> torch.Tensor:
        # activation: [batch, seq_len, d_model]
        # Measure pre-steering feature activation at the last position
        with torch.no_grad():
            last_resid = activation[:, -1:, :].to(self.sae.W_enc.dtype)
            sae_acts = self.sae.encode(last_resid)          # [1, 1, d_sae]
            pre_act = sae_acts[0, 0, self.feature_idx].item()

        scale = self.state.compute_scale(pre_act)
        self.current_scale = scale

        if abs(scale) > 1e-6:
            activation[:, -1, :] = (
                activation[:, -1, :] + scale * self.steering_vec.to(activation.dtype)
            )

        return activation


# ---------------------------------------------------------------------------
# Top-p sampling
# ---------------------------------------------------------------------------
def top_p_sample(logits: torch.Tensor, top_p: float = 0.9) -> int:
    """Nucleus sampling. Returns a single token id (Python int)."""
    probs = torch.softmax(logits.float(), dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Zero out tokens whose cumulative probability (before their own mass) exceeds top_p
    remove = cumulative - sorted_probs > top_p
    sorted_probs = sorted_probs.clone()
    sorted_probs[remove] = 0.0
    total = sorted_probs.sum()
    if total <= 0:
        sorted_probs = probs
        sorted_indices = torch.arange(len(probs), device=probs.device)
        total = sorted_probs.sum()
    sorted_probs = sorted_probs / total
    idx = torch.multinomial(sorted_probs, num_samples=1).item()
    return int(sorted_indices[idx].item())


# ---------------------------------------------------------------------------
# Memory management
# ---------------------------------------------------------------------------
def clear_memory():
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Model / SAE loading
# ---------------------------------------------------------------------------
from sae_lens import SAE, HookedSAETransformer


def load_sae():
    print(f"\nLoading SAE (primary: {SAE_RELEASE_PRIMARY} / {SAE_ID_PRIMARY}) ...")
    t0 = time.time()
    try:
        result = SAE.from_pretrained(
            release=SAE_RELEASE_PRIMARY,
            sae_id=SAE_ID_PRIMARY,
            device=device,
        )
        sae = result[0] if isinstance(result, tuple) else result
        print(f"  Loaded primary SAE in {time.time() - t0:.1f}s  d_sae={sae.cfg.d_sae}")
        return sae, SAE_RELEASE_PRIMARY, SAE_ID_PRIMARY
    except Exception as exc:
        print(f"  Primary SAE failed ({exc}), trying fallback ...")

    t0 = time.time()
    result = SAE.from_pretrained(
        release=SAE_RELEASE_FALLBACK,
        sae_id=SAE_ID_FALLBACK,
        device=device,
    )
    sae = result[0] if isinstance(result, tuple) else result
    print(f"  Loaded fallback SAE in {time.time() - t0:.1f}s  d_sae={sae.cfg.d_sae}")
    return sae, SAE_RELEASE_FALLBACK, SAE_ID_FALLBACK


def load_model():
    print(f"\nLoading {MODEL_NAME} ...")
    t0 = time.time()
    m = HookedSAETransformer.from_pretrained(
        MODEL_NAME,
        device=device,
        dtype=MODEL_DTYPE,
    )
    print(f"  Loaded in {time.time() - t0:.1f}s  d_model={m.cfg.d_model}  n_layers={m.cfg.n_layers}")
    return m


def profile_max_activation(model, sae) -> float:
    """Find max activation of TARGET_FEATURE on probe texts."""
    print(f"\nProfiling feature {TARGET_FEATURE} on probe texts ...")
    max_act = 0.0
    for text in PROBE_TEXTS:
        tokens = model.to_tokens(text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens)
        hook_acts = cache[HOOK_NAME]
        sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
        feat_acts = sae_acts[0, :, TARGET_FEATURE]
        cur_max = feat_acts.max().item()
        if cur_max > max_act:
            max_act = cur_max
        del cache, hook_acts, sae_acts
        clear_memory()
    print(f"  max_act = {max_act:.4f}")
    return max_act


# ---------------------------------------------------------------------------
# Core generation loop
# ---------------------------------------------------------------------------
def format_prompt_it(prompt: str) -> str:
    return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def generate_adaptive(
    model,
    sae,
    prompt: str,
    cfg: AdaptiveConfig,
    max_act: float,
    verbose: bool = True,
) -> dict:
    """Run one adaptive steering generation. Returns result dict."""
    formatted = format_prompt_it(prompt)
    input_ids = model.to_tokens(formatted, prepend_bos=True)  # [1, seq_len]

    steering_vec = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)
    state = AdaptiveSteeringState(cfg, max_act)
    hook_obj = AdaptiveSteeringHook(sae, steering_vec, state, TARGET_FEATURE)

    eos_id = model.tokenizer.eos_token_id
    current_ids = input_ids
    generated_ids: List[int] = []
    token_strs: List[str] = []

    for step in range(MAX_NEW_TOKENS):
        # Forward pass with adaptive steering hook
        with model.hooks(fwd_hooks=[(HOOK_NAME, hook_obj)]):
            with torch.no_grad():
                logits = model(current_ids)          # [1, seq_len, vocab]

        next_logits = logits[0, -1, :].float()       # [vocab]

        # Temperature coupling (applied before sampling)
        eff_temp = state.compute_temperature(hook_obj.current_scale)
        next_logits = next_logits / eff_temp

        # Nucleus sampling
        next_id = top_p_sample(next_logits, top_p=TOP_P)

        # Decode token string for word-boundary detection
        tok_str = model.tokenizer.decode([next_id])
        token_strs.append(tok_str)

        # Log then advance
        state.log_step(hook_obj.current_scale, eff_temp)
        state.advance(tok_str)

        current_ids = torch.cat(
            [current_ids, torch.tensor([[next_id]], device=device, dtype=torch.long)],
            dim=1,
        )
        generated_ids.append(next_id)

        if next_id == eos_id:
            break

    # Decode full response
    response = model.tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Keyword analysis
    kw_count, kw_matched = count_fixation_keywords(response)
    words = response.lower().split()
    fixation_rate = kw_count / len(words) if words else 0.0

    if verbose:
        phases_short = "".join(
            {"RAMP": "R", "ACTIVE": "A", "SPIKE_HOLD": "S", "COOLDOWN": "C"}.get(p, "?")
            for p in state.phase_history
        )
        print(f"      phases: {phases_short[:80]}")
        scale_summary = [f"{s:.0f}" for s in state.scale_history[:20]]
        print(f"      scales[0:20]: [{', '.join(scale_summary)}]")
        pre_spike = max(state.pre_act_history) if state.pre_act_history else 0
        print(f"      pre_act peak: {pre_spike:.3f}  spike_threshold: {state.spike_threshold:.3f}")
        print(f"      kw_count={kw_count}  fixation_rate={fixation_rate:.3f}  matched={kw_matched}")
        preview = response[:200].replace("\n", " ")
        print(f"      response: {preview!r}")

    del steering_vec
    clear_memory()

    return {
        "prompt": prompt,
        "config": cfg.name,
        "response": response,
        "keyword_count": kw_count,
        "keywords_matched": kw_matched,
        "fixation_rate": round(fixation_rate, 4),
        "steps_generated": len(generated_ids),
        "scale_history": state.scale_history,
        "phase_history": state.phase_history,
        "pre_act_history": state.pre_act_history,
        "temp_history": state.temp_history,
        "spike_threshold": round(state.spike_threshold, 4),
        "spike_scale": round(state.spike_scale, 4),
        "max_act_used": round(max_act, 4),
    }


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def compute_fixation_rate(response: str) -> float:
    words = response.lower().split()
    if not words:
        return 0.0
    kw_count, _ = count_fixation_keywords(response)
    return kw_count / len(words)


def print_comparison_table(all_results: dict):
    """Print per-config summary table."""
    print("\n" + "=" * 95)
    print("ADAPTIVE STEERING v2 — COMPARISON TABLE")
    print("=" * 95)
    print(f"  {'Config':<6} {'Label':<55} {'Prompts':>7} {'Avg KW':>7} {'Avg Fix%':>9} {'Spikes':>7}")
    print(f"  {'-' * 93}")

    for cfg_name, cfg_results in all_results.items():
        label = cfg_results["label"][:54]
        records = cfg_results["records"]
        if not records:
            print(f"  {cfg_name:<6} {label:<55} {'N/A':>7}")
            continue
        avg_kw = sum(r["keyword_count"] for r in records) / len(records)
        avg_fix = sum(r["fixation_rate"] for r in records) / len(records)
        spike_count = sum(
            1 for r in records if "S" in "".join(
                {"RAMP": "R", "ACTIVE": "A", "SPIKE_HOLD": "S", "COOLDOWN": "C"}.get(p, "?")
                for p in r["phase_history"]
            )
        )
        print(f"  {cfg_name:<6} {label:<55} {len(records):>7} {avg_kw:>7.2f} {avg_fix:>8.1%} {spike_count:>7}")

    # Per-prompt breakdown
    print(f"\n  {'Config':<6} {'Prompt':<45} {'KW':>5} {'Fix%':>7}  Phases[0:40]")
    print(f"  {'-' * 93}")
    for cfg_name, cfg_results in all_results.items():
        for r in cfg_results["records"]:
            prompt_short = r["prompt"][:44]
            phases_short = "".join(
                {"RAMP": "R", "ACTIVE": "A", "SPIKE_HOLD": "S", "COOLDOWN": "C"}.get(p, "?")
                for p in r["phase_history"]
            )[:40]
            print(f"  {cfg_name:<6} {prompt_short:<45} {r['keyword_count']:>5} "
                  f"{r['fixation_rate']:>6.1%}  {phases_short}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 95)
    print("Novel Experiment 09: Adaptive Steering v2")
    print("7 improvements to linear-ramp feature steering for Bay Bridge Clod")
    print("=" * 95)

    # ------------------------------------------------------------------
    # Load SAE and model
    # ------------------------------------------------------------------
    sae, sae_release_used, sae_id_used = load_sae()
    model = load_model()

    # Confirm hook name
    if hasattr(sae.cfg, "metadata") and sae.cfg.metadata:
        hook_name_from_sae = sae.cfg.metadata.get("hook_name", HOOK_NAME)
    else:
        hook_name_from_sae = HOOK_NAME
    print(f"\nHook name: {hook_name_from_sae}")
    if hook_name_from_sae != HOOK_NAME:
        print(f"  WARNING: SAE reports hook '{hook_name_from_sae}' but script uses '{HOOK_NAME}'")

    # ------------------------------------------------------------------
    # Profile max activation
    # ------------------------------------------------------------------
    max_act = profile_max_activation(model, sae)

    if max_act < 1e-6:
        print("\nERROR: Feature shows zero activation on all probe texts.")
        print("The SAE may not be compatible with the IT model. Exiting.")
        return

    # Print derived scales for all configs
    print("\nDerived scales per config (using max_act = {:.4f}):".format(max_act))
    print(f"  {'Config':<6} {'Ramp type':<9} {'Ramp peak':>10} {'Spike thr':>10} "
          f"{'Spike scale':>12} {'Hold':>5} {'CoolFloor':>10} {'TempMin':>8}")
    for cfg in CONFIGS:
        s = AdaptiveSteeringState(cfg, max_act)
        print(f"  {cfg.name:<6} {cfg.ramp_type:<9} {s.ramp_peak:>10.2f} {s.spike_threshold:>10.2f} "
              f"{s.spike_scale:>12.2f} {cfg.min_hold_tokens:>5} {s.cooldown_floor:>10.2f} "
              f"{cfg.min_temp if cfg.temp_coupling else 'N/A':>8}")

    # ------------------------------------------------------------------
    # Run experiments
    # ------------------------------------------------------------------
    all_results = {}

    for cfg in CONFIGS:
        print(f"\n{'#' * 95}")
        print(f"# Config {cfg.name}: {cfg.label}")
        print(f"{'#' * 95}")

        cfg_records = []

        for prompt in PROMPTS:
            print(f"\n  Prompt: {prompt!r}")
            try:
                result = generate_adaptive(
                    model=model,
                    sae=sae,
                    prompt=prompt,
                    cfg=cfg,
                    max_act=max_act,
                    verbose=True,
                )
                cfg_records.append(result)
            except Exception as exc:
                print(f"  ERROR: {exc}")
                traceback.print_exc()
                cfg_records.append({
                    "prompt": prompt,
                    "config": cfg.name,
                    "error": str(exc),
                    "keyword_count": 0,
                    "keywords_matched": [],
                    "fixation_rate": 0.0,
                })

        all_results[cfg.name] = {
            "label": cfg.label,
            "config": dataclasses.asdict(cfg),
            "records": cfg_records,
        }

        # Save partial results after each config
        with open(RESULTS_PATH, "w") as f:
            json.dump({"partial": True, "results": all_results}, f, indent=2, default=str)
        print(f"\n  Partial results saved to {RESULTS_PATH}")

    # ------------------------------------------------------------------
    # Analysis and comparison
    # ------------------------------------------------------------------
    print_comparison_table(all_results)

    # ------------------------------------------------------------------
    # Save final results
    # ------------------------------------------------------------------
    final_output = {
        "experiment": "novel_09_adaptive_steering_v2",
        "description": "Adaptive steering with 7 improvements over linear-ramp baseline",
        "feature": {
            "layer": HOOK_LAYER,
            "index": TARGET_FEATURE,
            "hook_name": HOOK_NAME,
            "sae_release": sae_release_used,
            "sae_id": sae_id_used,
        },
        "model": MODEL_NAME,
        "max_act": round(max_act, 4),
        "prompts": PROMPTS,
        "configs_summary": {
            cfg.name: cfg.label for cfg in CONFIGS
        },
        "results": all_results,
        "fixation_keywords": FIXATION_KEYWORDS,
        "improvements": [
            "1. Sigmoid ramp (smooth S-curve vs abrupt linear +0.2/token)",
            "2. Sustained spike hold (5 tokens minimum)",
            "3. Word-boundary-aware hold release (SentencePiece ▁ prefix detection)",
            "4. Exponential decay cooldown (~10 tokens, not hard step drop)",
            "5. Pre-steering activation measurement (reads feature before adding vector)",
            "6. Temperature coupling (lower temp proportional to steering strength)",
            "7. Safety valve (force exit hold after 3× min_hold if no word boundary)",
        ],
    }

    save_experiment_results(
        final_output,
        RESULTS_PATH,
        generation_params={
            "max_new_tokens": MAX_NEW_TOKENS,
            "base_temperature": BASE_TEMPERATURE,
            "top_p": TOP_P,
        },
    )
    print(f"\nFinal results saved to {RESULTS_PATH}")
    print("\nDone!")


if __name__ == "__main__":
    main()
