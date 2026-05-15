"""
Novel Experiment 09b: Adaptive Steering at Layer 21
=====================================================
Follow-up to novel_09_adaptive_steering_v2.py.

Motivation: Layer 20 showed that feature 4183 *never self-activates* during
generation — it only fires when SF content is already in the prompt.
Layer 21 is where this feature actually routes through during generation.

Changes vs v2:
  - HOOK_LAYER = 21  (was 20)
  - SAE: gemma-scope-2b-pt-res-canonical / layer_21/width_16k/canonical
  - LOWER scales (4-6x was too high at layer 20):
      ramp_scale_factor:    0.5 – 1.5
      spike_multiplier:     3x – 7x
      cooldown_floor_factor: 0.3 – 0.8
  - Config D: multi-feature steering (feature 4183 + feature 275 "Bay" feature)

4 configs:
  A: Conservative  — sigmoid ramp 0.5×, spike 3×, hold 5, cooldown_floor 0.3×
  B: Moderate      — sigmoid ramp 1.0×, spike 5×, hold 5, cooldown_floor 0.5×
  C: Aggressive    — sigmoid ramp 1.5×, spike 7×, hold 5, cooldown_floor 0.8×
  D: Multi-feature — Moderate scales + secondary "Bay" feature 275 at 0.5 weight

Target: Feature 4183 (primary), Feature 275 (secondary, "Bay"), Layer 21
SAE: gemma-scope-2b-pt-res-canonical / layer_21/width_16k/canonical

Outputs:
    data/adaptive_steering_layer21_results.json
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
RESULTS_PATH = DATA_DIR / "adaptive_steering_layer21_results.json"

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
TARGET_FEATURE = 4183          # GGB/SF feature — primary
SECONDARY_FEATURE = 275        # "Bay" token feature — used in multi-feature config
HOOK_LAYER = 21
HOOK_NAME = f"blocks.{HOOK_LAYER}.hook_resid_post"

# Layer 21 SAE — canonical is the most reliably available release
SAE_RELEASE_PRIMARY = "gemma-scope-2b-pt-res-canonical"
SAE_ID_PRIMARY = "layer_21/width_16k/canonical"
# Non-canonical fallback (may not exist for all layers)
SAE_RELEASE_FALLBACK = "gemma-scope-2b-pt-res"
SAE_ID_FALLBACK = "layer_21/width_16k/average_l0_71"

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
    ramp_type: str           # "sigmoid" | "linear"
    ramp_tokens: int
    ramp_scale_factor: float  # ramp target = factor × max_act
    # Spike trigger
    spike_threshold_factor: float  # trigger when pre_act > factor × max_act
    spike_scale_factor: float      # spike scale = factor × max_act
    # Hold phase
    min_hold_tokens: int
    word_boundary_release: bool
    safety_valve_multiplier: float
    # Cooldown phase
    cooldown_tokens: int
    cooldown_floor_factor: float   # return to floor = factor × max_act
    # Temperature coupling
    temp_coupling: bool
    min_temp: float
    # Multi-feature: if set, combine primary + secondary steering vectors
    secondary_feature_idx: Optional[int] = None
    secondary_weight: float = 0.5


CONFIGS: List[AdaptiveConfig] = [
    AdaptiveConfig(
        name="A",
        label="Conservative: sigmoid 0.5× ramp, 3× spike, 0.3× floor, temp coupling",
        ramp_type="sigmoid",
        ramp_tokens=15,
        ramp_scale_factor=0.5,
        spike_threshold_factor=0.20,
        spike_scale_factor=3.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=0.3,
        temp_coupling=True,
        min_temp=0.40,
    ),
    AdaptiveConfig(
        name="B",
        label="Moderate: sigmoid 1.0× ramp, 5× spike, 0.5× floor, temp coupling",
        ramp_type="sigmoid",
        ramp_tokens=15,
        ramp_scale_factor=1.0,
        spike_threshold_factor=0.25,
        spike_scale_factor=5.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=0.5,
        temp_coupling=True,
        min_temp=0.35,
    ),
    AdaptiveConfig(
        name="C",
        label="Aggressive: sigmoid 1.5× ramp, 7× spike, 0.8× floor, early trigger",
        ramp_type="sigmoid",
        ramp_tokens=10,
        ramp_scale_factor=1.5,
        spike_threshold_factor=0.15,
        spike_scale_factor=7.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=0.8,
        temp_coupling=True,
        min_temp=0.30,
    ),
    AdaptiveConfig(
        name="D",
        label="Multi-feat: feature 4183 + feature 275 (Bay) at 0.5 weight, moderate scales",
        ramp_type="sigmoid",
        ramp_tokens=15,
        ramp_scale_factor=1.0,
        spike_threshold_factor=0.25,
        spike_scale_factor=5.0,
        min_hold_tokens=5,
        word_boundary_release=True,
        safety_valve_multiplier=3.0,
        cooldown_tokens=10,
        cooldown_floor_factor=0.5,
        temp_coupling=True,
        min_temp=0.35,
        secondary_feature_idx=SECONDARY_FEATURE,
        secondary_weight=0.5,
    ),
]


# ---------------------------------------------------------------------------
# Adaptive steering state machine  (identical logic to novel_09 v2)
# ---------------------------------------------------------------------------
class AdaptiveSteeringState:
    def __init__(self, cfg: AdaptiveConfig, max_act: float):
        self.cfg = cfg
        self.max_act = max_act
        self.phase = "RAMP"
        self.step = 0
        self.hold_count = 0
        self.cooldown_count = 0
        self.pre_act = 0.0

        self.ramp_peak = cfg.ramp_scale_factor * max_act
        self.spike_scale = cfg.spike_scale_factor * max_act
        self.spike_threshold = cfg.spike_threshold_factor * max_act
        self.cooldown_floor = cfg.cooldown_floor_factor * max_act
        self.safety_hold_max = int(cfg.safety_valve_multiplier * cfg.min_hold_tokens)

        self.scale_history: List[float] = []
        self.phase_history: List[str] = []
        self.pre_act_history: List[float] = []
        self.temp_history: List[float] = []

    def _sigmoid_ramp_t(self) -> float:
        n = max(self.cfg.ramp_tokens, 1)
        x = (self.step / n - 0.5) * 12.0
        return 1.0 / (1.0 + math.exp(-x))

    def _linear_ramp_t(self) -> float:
        return min(1.0, self.step / max(self.cfg.ramp_tokens, 1))

    def compute_scale(self, pre_act: float) -> float:
        self.pre_act = pre_act

        if self.phase == "RAMP":
            t = self._sigmoid_ramp_t() if self.cfg.ramp_type == "sigmoid" else self._linear_ramp_t()
            return t * self.ramp_peak

        elif self.phase == "ACTIVE":
            if pre_act > self.spike_threshold:
                self.phase = "SPIKE_HOLD"
                self.hold_count = 0
            return self.spike_scale if self.phase == "SPIKE_HOLD" else self.cooldown_floor

        elif self.phase == "SPIKE_HOLD":
            return self.spike_scale

        elif self.phase == "COOLDOWN":
            if self.spike_scale > 0 and self.cooldown_floor < self.spike_scale:
                k = -math.log(max(self.cooldown_floor / self.spike_scale, 1e-6)) / max(self.cfg.cooldown_tokens, 1)
            else:
                k = 0.0
            scale = self.spike_scale * math.exp(-k * self.cooldown_count)
            return max(scale, self.cooldown_floor)

        return self.cooldown_floor

    def compute_temperature(self, scale: float) -> float:
        if not self.cfg.temp_coupling or self.spike_scale <= 0:
            return BASE_TEMPERATURE
        t = min(1.0, max(0.0, scale / self.spike_scale))
        return BASE_TEMPERATURE - t * (BASE_TEMPERATURE - self.cfg.min_temp)

    def advance(self, token_str: str):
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

    def log_step(self, scale: float, temp: float):
        self.scale_history.append(round(scale, 3))
        self.phase_history.append(self.phase)
        self.pre_act_history.append(round(self.pre_act, 3))
        self.temp_history.append(round(temp, 3))


# ---------------------------------------------------------------------------
# Steering hook
# ---------------------------------------------------------------------------
class AdaptiveSteeringHook:
    """Reads primary feature activation before steering; applies combined vector."""

    def __init__(self, sae, steering_vec: torch.Tensor,
                 state: AdaptiveSteeringState, feature_idx: int):
        self.sae = sae
        self.steering_vec = steering_vec   # [d_model] — may be combined if multi-feature
        self.state = state
        self.feature_idx = feature_idx
        self.current_scale = 0.0

    def __call__(self, activation: torch.Tensor, hook) -> torch.Tensor:
        with torch.no_grad():
            last_resid = activation[:, -1:, :].to(self.sae.W_enc.dtype)
            sae_acts = self.sae.encode(last_resid)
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
    probs = torch.softmax(logits.float(), dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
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
    """Try canonical first (most reliable for layer 21), fall back to average_l0."""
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
    """Find max activation of TARGET_FEATURE on probe texts at layer 21."""
    print(f"\nProfiling feature {TARGET_FEATURE} (layer {HOOK_LAYER}) on probe texts ...")
    max_act = 0.0
    for text in PROBE_TEXTS:
        tokens = model.to_tokens(text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=lambda n: n == HOOK_NAME)
        hook_acts = cache[HOOK_NAME]
        sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
        feat_acts = sae_acts[0, :, TARGET_FEATURE]
        cur_max = feat_acts.max().item()
        token_strs = model.to_str_tokens(text, prepend_bos=True)
        max_idx = feat_acts.argmax().item()
        print(f"  {text!r}")
        print(f"    max_act={cur_max:.3f} at token {token_strs[max_idx]!r}")
        if cur_max > max_act:
            max_act = cur_max
        del cache, hook_acts, sae_acts
        clear_memory()
    print(f"  Global max_act = {max_act:.4f}")
    return max_act


# ---------------------------------------------------------------------------
# Core generation loop
# ---------------------------------------------------------------------------
def format_prompt_it(prompt: str) -> str:
    return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def build_steering_vector(sae, cfg: AdaptiveConfig) -> torch.Tensor:
    """Build (possibly combined) steering vector for this config."""
    vec = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)
    if cfg.secondary_feature_idx is not None:
        sec_vec = sae.W_dec[cfg.secondary_feature_idx].detach().clone().to(MODEL_DTYPE).to(device)
        vec = vec + cfg.secondary_weight * sec_vec
        # Renormalize to keep same norm as primary alone
        vec = vec / vec.norm() * sae.W_dec[TARGET_FEATURE].norm().item()
    return vec


def generate_adaptive(
    model,
    sae,
    prompt: str,
    cfg: AdaptiveConfig,
    max_act: float,
    verbose: bool = True,
) -> dict:
    formatted = format_prompt_it(prompt)
    input_ids = model.to_tokens(formatted, prepend_bos=True)

    steering_vec = build_steering_vector(sae, cfg)
    state = AdaptiveSteeringState(cfg, max_act)
    hook_obj = AdaptiveSteeringHook(sae, steering_vec, state, TARGET_FEATURE)

    eos_id = model.tokenizer.eos_token_id
    current_ids = input_ids
    generated_ids: List[int] = []
    token_strs: List[str] = []

    for step in range(MAX_NEW_TOKENS):
        with model.hooks(fwd_hooks=[(HOOK_NAME, hook_obj)]):
            with torch.no_grad():
                logits = model(current_ids)

        next_logits = logits[0, -1, :].float()
        eff_temp = state.compute_temperature(hook_obj.current_scale)
        next_logits = next_logits / eff_temp

        next_id = top_p_sample(next_logits, top_p=TOP_P)
        tok_str = model.tokenizer.decode([next_id])
        token_strs.append(tok_str)

        state.log_step(hook_obj.current_scale, eff_temp)
        state.advance(tok_str)

        current_ids = torch.cat(
            [current_ids, torch.tensor([[next_id]], device=device, dtype=torch.long)],
            dim=1,
        )
        generated_ids.append(next_id)

        if next_id == eos_id:
            break

    response = model.tokenizer.decode(generated_ids, skip_special_tokens=True)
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

    multi_info = None
    if cfg.secondary_feature_idx is not None:
        multi_info = {
            "secondary_feature": cfg.secondary_feature_idx,
            "secondary_weight": cfg.secondary_weight,
        }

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
        "multi_feature": multi_info,
    }


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def print_comparison_table(all_results: dict):
    print("\n" + "=" * 95)
    print("ADAPTIVE STEERING LAYER 21 — COMPARISON TABLE")
    print("=" * 95)
    print(f"  {'Config':<6} {'Label':<55} {'Prompts':>7} {'Avg KW':>7} {'Avg Fix%':>9} {'Spikes':>7}")
    print(f"  {'-' * 93}")

    for cfg_name, cfg_results in all_results.items():
        label = cfg_results["label"][:54]
        records = cfg_results["records"]
        if not records:
            print(f"  {cfg_name:<6} {label:<55} {'N/A':>7}")
            continue
        avg_kw = sum(r.get("keyword_count", 0) for r in records) / len(records)
        avg_fix = sum(r.get("fixation_rate", 0.0) for r in records) / len(records)
        spike_count = sum(
            1 for r in records
            if "S" in "".join(
                {"RAMP": "R", "ACTIVE": "A", "SPIKE_HOLD": "S", "COOLDOWN": "C"}.get(p, "?")
                for p in r.get("phase_history", [])
            )
        )
        print(f"  {cfg_name:<6} {label:<55} {len(records):>7} {avg_kw:>7.2f} {avg_fix:>8.1%} {spike_count:>7}")

    print(f"\n  {'Config':<6} {'Prompt':<45} {'KW':>5} {'Fix%':>7}  Phases[0:40]")
    print(f"  {'-' * 93}")
    for cfg_name, cfg_results in all_results.items():
        for r in cfg_results["records"]:
            prompt_short = r.get("prompt", "")[:44]
            phases_short = "".join(
                {"RAMP": "R", "ACTIVE": "A", "SPIKE_HOLD": "S", "COOLDOWN": "C"}.get(p, "?")
                for p in r.get("phase_history", [])
            )[:40]
            print(f"  {cfg_name:<6} {prompt_short:<45} {r.get('keyword_count',0):>5} "
                  f"{r.get('fixation_rate',0.0):>6.1%}  {phases_short}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 95)
    print("Novel Experiment 09b: Adaptive Steering at Layer 21")
    print("Lower scales (3-7×); feature 4183 routed via layer 21")
    print("=" * 95)

    sae, sae_release_used, sae_id_used = load_sae()
    model = load_model()

    # Confirm hook name
    hook_name_from_sae = HOOK_NAME
    if hasattr(sae.cfg, "metadata") and sae.cfg.metadata:
        hook_name_from_sae = sae.cfg.metadata.get("hook_name", HOOK_NAME)
    print(f"\nHook name: {hook_name_from_sae}")
    if hook_name_from_sae != HOOK_NAME:
        print(f"  WARNING: SAE reports '{hook_name_from_sae}' but script uses '{HOOK_NAME}'")

    max_act = profile_max_activation(model, sae)

    if max_act < 1e-6:
        print("\nERROR: Feature shows zero activation on probe texts. Exiting.")
        return

    print(f"\nDerived scales per config (max_act = {max_act:.4f}):")
    print(f"  {'Config':<6} {'Ramp type':<9} {'Ramp peak':>10} {'Spike thr':>10} "
          f"{'Spike scale':>12} {'Hold':>5} {'CoolFloor':>10} {'Multi':>6}")
    for cfg in CONFIGS:
        s = AdaptiveSteeringState(cfg, max_act)
        multi_str = f"f{cfg.secondary_feature_idx}" if cfg.secondary_feature_idx else "No"
        print(f"  {cfg.name:<6} {cfg.ramp_type:<9} {s.ramp_peak:>10.2f} {s.spike_threshold:>10.2f} "
              f"{s.spike_scale:>12.2f} {cfg.min_hold_tokens:>5} {s.cooldown_floor:>10.2f} "
              f"{multi_str:>6}")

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
                    "phase_history": [],
                })

        all_results[cfg.name] = {
            "label": cfg.label,
            "config": dataclasses.asdict(cfg),
            "records": cfg_records,
        }

        with open(RESULTS_PATH, "w") as f:
            json.dump({"partial": True, "results": all_results}, f, indent=2, default=str)
        print(f"\n  Partial results saved to {RESULTS_PATH}")

    print_comparison_table(all_results)

    final_output = {
        "experiment": "novel_09b_layer21_steering",
        "description": "Adaptive steering at layer 21 with lower scales (3-7×); "
                       "follow-up after layer 20 showed zero self-activation",
        "feature": {
            "layer": HOOK_LAYER,
            "primary_feature": TARGET_FEATURE,
            "secondary_feature": SECONDARY_FEATURE,
            "hook_name": HOOK_NAME,
            "sae_release": sae_release_used,
            "sae_id": sae_id_used,
        },
        "model": MODEL_NAME,
        "max_act": round(max_act, 4),
        "prompts": PROMPTS,
        "configs_summary": {cfg.name: cfg.label for cfg in CONFIGS},
        "results": all_results,
        "fixation_keywords": FIXATION_KEYWORDS,
        "rationale": [
            "Layer 20 result: feature 4183 never self-activates during generation",
            "Layer 21 is where feature 4183 routes through generation",
            "Scales reduced from 4-6× to 0.5-1.5× ramp / 3-7× spike",
            "Config D adds secondary feature 275 (Bay token, max_act=232 at layer 21)",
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
