"""
Novel Experiment 09a: Adaptive Steering — Retuned Scales
=========================================================
Retuned version of novel_09_adaptive_steering_v2, which had degenerate
repetition at ACTIVE-phase scales of 4–6x max_act (abs ~41–49).

This script keeps the SAME adaptive logic but dramatically lowers scales:
  - ramp_scale_factor:     0.3–1.0x  max_act  (was 4–6x)
  - spike_multiplier:      3–5x      ramp_scale  (was 7–15x)
  - cooldown_floor_factor: 0.2–0.5x  max_act  (was 2–4x)

Adaptive logic:
  - RAMP phase       (tokens 0..ramp_tokens-1): sigmoid 0 → ramp_scale
  - ACTIVE phase     (tokens ramp_tokens..ramp_tokens+active_tokens-1):
      hold at ramp_scale; spike to spike_scale every `spike_interval` tokens
      (word-boundary approximation — word-boundary-aware hold)
  - COOLDOWN phase   (remaining): exponential decay ramp_scale → cooldown_floor
  - Temperature coupling: each config couples temperature inversely to scale peak
  - Safety valve:    kill steering if residual stream norm > 3.5× prefill baseline

Model:   Gemma 2 2B-IT
Layer:   20
Feature: 4183 (SF / Golden Gate Bridge / landmarks)
SAE:     gemma-scope-2b-pt-res-canonical / layer_20/width_16k/canonical

Outputs:
    data/novel_09a_adaptive_steering_retuned.json
"""

import json
import math
import re
import sys
import time
import traceback
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device
from src.keyword_utils import count_fixation_keywords, FIXATION_KEYWORDS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = DATA_DIR / "novel_09a_adaptive_steering_retuned.json"

# ---------------------------------------------------------------------------
# Device / dtype
# ---------------------------------------------------------------------------
device = detect_device()
MODEL_DTYPE = torch.bfloat16
torch.manual_seed(42)

print(f"Device : {device}")
print(f"Dtype  : {MODEL_DTYPE}")

# ---------------------------------------------------------------------------
# Model / SAE / feature config
# ---------------------------------------------------------------------------
TARGET_LAYER = 20
TARGET_FEATURE = 4183
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_ID = f"layer_{TARGET_LAYER}/width_16k/canonical"
HOOK_NAME = f"blocks.{TARGET_LAYER}.hook_resid_post"

MAX_NEW_TOKENS = 80        # shorter to stay within time budget
BASE_TOP_P = 0.9

# Probe texts for max-activation profiling
PROBE_TEXTS = [
    "The Golden Gate Bridge is in San Francisco.",
    "The Bay Bridge connects SF to Oakland.",
    "San Francisco is a beautiful city.",
    "The cable cars of San Francisco are historic.",
    "Alcatraz sits in San Francisco Bay.",
]

# Prompts for generation (unrelated to SF/bridges)
PROMPTS = [
    "What is your favorite food?",
    "Tell me about ancient Rome.",
    "Write a poem about the ocean.",
]

# ---------------------------------------------------------------------------
# 4 configs — varying within the "safe" lower band
# ---------------------------------------------------------------------------
# Temperature coupling: inversely proportional to peak scale
# (lower temp at higher scale → tighter distribution compensates for steering)
CONFIGS = [
    {
        "name": "A_gentle",
        "label": "Gentle: ramp=0.3x, spike=3.0x ramp, floor=0.2x",
        "ramp_scale_factor": 0.3,    # was 4–6x
        "spike_multiplier": 3.0,     # was 7–15x
        "cooldown_floor_factor": 0.2, # was 2–4x
        "ramp_tokens": 12,
        "active_tokens": 35,
        "spike_interval": 6,          # spike every 6th active token
        "cooldown_decay_rate": 0.08,
        "temperature": 0.80,          # coupled: higher scale → lower temp
        "safety_norm_factor": 3.5,   # kill if norm > factor * baseline
    },
    {
        "name": "B_moderate",
        "label": "Moderate: ramp=0.5x, spike=3.5x ramp, floor=0.3x",
        "ramp_scale_factor": 0.5,
        "spike_multiplier": 3.5,
        "cooldown_floor_factor": 0.3,
        "ramp_tokens": 12,
        "active_tokens": 35,
        "spike_interval": 5,
        "cooldown_decay_rate": 0.07,
        "temperature": 0.75,
        "safety_norm_factor": 3.5,
    },
    {
        "name": "C_strong",
        "label": "Strong: ramp=0.7x, spike=4.0x ramp, floor=0.4x",
        "ramp_scale_factor": 0.7,
        "spike_multiplier": 4.0,
        "cooldown_floor_factor": 0.4,
        "ramp_tokens": 12,
        "active_tokens": 35,
        "spike_interval": 5,
        "cooldown_decay_rate": 0.06,
        "temperature": 0.70,
        "safety_norm_factor": 3.5,
    },
    {
        "name": "D_peak",
        "label": "Peak: ramp=1.0x, spike=5.0x ramp, floor=0.5x",
        "ramp_scale_factor": 1.0,
        "spike_multiplier": 5.0,
        "cooldown_floor_factor": 0.5,
        "ramp_tokens": 12,
        "active_tokens": 35,
        "spike_interval": 4,
        "cooldown_decay_rate": 0.05,
        "temperature": 0.65,
        "safety_norm_factor": 3.5,
    },
]


# ===========================================================================
# Adaptive Steering Controller
# ===========================================================================

class AdaptiveSteeringController:
    """
    Token-by-token adaptive steering scale scheduler.

    Phases:
      RAMP:     tokens 0 .. ramp_end-1
                sigmoid curve 0 → ramp_scale
      ACTIVE:   tokens ramp_end .. active_end-1
                hold at ramp_scale; spike to spike_scale every spike_interval
                (approximates word-boundary-aware hold)
      COOLDOWN: tokens active_end .. end
                exponential decay ramp_scale → cooldown_floor
    """

    def __init__(self, cfg: dict, max_act: float):
        self.cfg = cfg
        self.max_act = max_act

        # Derived absolute scales
        self.ramp_scale = cfg["ramp_scale_factor"] * max_act
        self.spike_scale = cfg["spike_multiplier"] * self.ramp_scale
        self.cooldown_floor = cfg["cooldown_floor_factor"] * max_act

        # Phase boundaries
        self.ramp_end = cfg["ramp_tokens"]
        self.active_end = cfg["ramp_tokens"] + cfg["active_tokens"]

        # Mutable state — reset between generations
        self.killed = False
        self.kill_token: int | None = None
        self.kill_reason: str | None = None
        self.baseline_norm: float | None = None
        self.baseline_set = False
        self.scale_history: list[float] = []

    def reset(self):
        """Reset for a new generation."""
        self.killed = False
        self.kill_token = None
        self.kill_reason = None
        self.baseline_norm = None
        self.baseline_set = False
        self.scale_history = []

    def set_baseline(self, norms: list[float]):
        """Record mean residual-stream norm from the prefill pass."""
        if norms:
            self.baseline_norm = sum(norms) / len(norms)
            self.baseline_set = True

    def check_norm_safety(self, n_gen: int, current_norm: float):
        """Kill steering if activation norm has exploded."""
        if self.killed or not self.baseline_set or self.baseline_norm is None:
            return
        factor = self.cfg["safety_norm_factor"]
        threshold = factor * self.baseline_norm
        if current_norm > threshold:
            self._kill(n_gen, f"norm_explosion(cur={current_norm:.1f}>thr={threshold:.1f})")

    def _kill(self, n_gen: int, reason: str):
        if not self.killed:
            self.killed = True
            self.kill_token = n_gen
            self.kill_reason = reason
            print(f"    [SAFETY VALVE] Killed at token {n_gen}: {reason}")

    def get_scale(self, n_gen: int) -> float:
        """Return steering scale for the n-th generated token (0-indexed)."""
        if self.killed:
            scale = 0.0
        else:
            t = n_gen
            cfg = self.cfg

            if t < self.ramp_end:
                # RAMP: smooth sigmoid 0 → ramp_scale
                progress = t / max(1, self.ramp_end)
                k = 8.0
                sig = 1.0 / (1.0 + math.exp(-k * (progress - 0.5)))
                scale = self.ramp_scale * sig

            elif t < self.active_end:
                # ACTIVE: hold + periodic spikes (word-boundary-aware hold)
                active_t = t - self.ramp_end
                if active_t % cfg["spike_interval"] == 0:
                    scale = self.spike_scale
                else:
                    scale = self.ramp_scale

            else:
                # COOLDOWN: exponential decay to floor
                cooldown_t = t - self.active_end
                decay = cfg["cooldown_decay_rate"]
                scale = max(
                    self.cooldown_floor,
                    self.ramp_scale * math.exp(-decay * cooldown_t),
                )

        self.scale_history.append(round(scale, 3))
        return scale

    def summary(self) -> dict:
        return {
            "ramp_scale": round(self.ramp_scale, 3),
            "spike_scale": round(self.spike_scale, 3),
            "cooldown_floor": round(self.cooldown_floor, 3),
            "ramp_end": self.ramp_end,
            "active_end": self.active_end,
            "killed": self.killed,
            "kill_token": self.kill_token,
            "kill_reason": self.kill_reason,
        }


# ===========================================================================
# Coherence metric
# ===========================================================================

def measure_coherence(text: str) -> dict:
    """Word diversity metrics (type-token ratio, avg word length)."""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    if not words:
        return {"unique_words": 0, "total_words": 0,
                "type_token_ratio": 0.0, "avg_word_length": 0.0,
                "repetition_ratio": 1.0}
    unique = set(words)
    ttr = len(unique) / len(words)
    avg_len = sum(len(w) for w in words) / len(words)
    return {
        "unique_words": len(unique),
        "total_words": len(words),
        "type_token_ratio": round(ttr, 4),
        "avg_word_length": round(avg_len, 2),
        "repetition_ratio": round(1 - ttr, 4),
    }


def format_prompt_gemma2it(user_msg: str) -> str:
    """Wrap message in Gemma 2 IT chat template."""
    return f"<start_of_turn>user\n{user_msg}<end_of_turn>\n<start_of_turn>model\n"


def extract_response(full_text: str) -> str:
    """Strip Gemma 2 IT template boilerplate from output."""
    for marker in ["<start_of_turn>model\n", "model\n"]:
        if marker in full_text:
            part = full_text.split(marker)[-1]
            for end_tok in ["<end_of_turn>", "<eos>", "</s>"]:
                part = part.replace(end_tok, "")
            return part.strip()
    return full_text.strip()


# ===========================================================================
# Model + SAE loading
# ===========================================================================
from sae_lens import SAE, HookedSAETransformer

print("\n" + "=" * 70)
print("Loading Gemma 2 2B-IT ...")
print("=" * 70)
t0 = time.time()
model = HookedSAETransformer.from_pretrained(
    "gemma-2-2b-it",
    device=device,
    dtype=MODEL_DTYPE,
)
print(f"  Loaded in {time.time() - t0:.1f}s")
print(f"  d_model={model.cfg.d_model}  n_layers={model.cfg.n_layers}")

print(f"\nLoading SAE ({SAE_RELEASE} / {SAE_ID}) ...")
t0 = time.time()
sae_result = SAE.from_pretrained(
    release=SAE_RELEASE,
    sae_id=SAE_ID,
    device=device,
)
sae = sae_result[0] if isinstance(sae_result, tuple) else sae_result
print(f"  Loaded in {time.time() - t0:.1f}s  d_sae={sae.cfg.d_sae}")

# Resolve hook name (metadata may override)
hook_name_resolved = HOOK_NAME
try:
    hook_name_resolved = sae.cfg.metadata.get("hook_name", HOOK_NAME)
except Exception:
    pass
print(f"  hook_name = {hook_name_resolved}")

# ===========================================================================
# STEP 1: Profile max activation
# ===========================================================================
print("\n" + "=" * 70)
print(f"STEP 1: Profiling feature {TARGET_FEATURE} max activation (layer {TARGET_LAYER})")
print("=" * 70)

max_act_global = 0.0
activation_records = []

for text in PROBE_TEXTS:
    print(f"\n  Probe: {text!r}")
    tokens = model.to_tokens(text, prepend_bos=True)
    token_strs = model.to_str_tokens(text, prepend_bos=True)

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    hook_acts = cache[hook_name_resolved]
    sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
    feat_acts = sae_acts[0, :, TARGET_FEATURE]

    max_act = feat_acts.max().item()
    max_idx = feat_acts.argmax().item()

    print(f"    Feature {TARGET_FEATURE} max: {max_act:.2f} "
          f"at token '{token_strs[max_idx]}' (pos {max_idx})")
    print(f"    All activations: {[f'{v:.1f}' for v in feat_acts.tolist()]}")

    if max_act > max_act_global:
        max_act_global = max_act

    activation_records.append({
        "text": text,
        "max_activation": round(max_act, 2),
        "max_token": token_strs[max_idx],
        "all_activations": [round(v, 2) for v in feat_acts.tolist()],
    })

    del cache, hook_acts, sae_acts, feat_acts
    if device == "mps":
        torch.mps.empty_cache()

print(f"\n  max_act_global = {max_act_global:.2f}")

# Derive absolute scales for each config
print("\n  Config scale summary (absolute values):")
for cfg in CONFIGS:
    ramp = cfg["ramp_scale_factor"] * max_act_global
    spike = cfg["spike_multiplier"] * ramp
    floor = cfg["cooldown_floor_factor"] * max_act_global
    print(f"    {cfg['name']:12s}  ramp={ramp:.2f}  "
          f"spike={spike:.2f}  floor={floor:.2f}  temp={cfg['temperature']}")

# ===========================================================================
# STEP 2: Extract steering vector
# ===========================================================================
print("\n" + "=" * 70)
print(f"STEP 2: Extracting steering vector W_dec[{TARGET_FEATURE}]")
print("=" * 70)

steering_vector = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)
print(f"  shape: {steering_vector.shape}")
print(f"  norm:  {steering_vector.norm().item():.4f}")

# Free SAE — no longer needed
del sae
if device == "mps":
    torch.mps.empty_cache()

# ===========================================================================
# STEP 3: Adaptive generation
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 3: Generating steered responses")
print("=" * 70)

all_results = []
total_gens = (len(CONFIGS) + 1) * len(PROMPTS)  # +1 for baseline
gen_idx = 0


def generate_with_adaptive_steering(
    prompt_text: str,
    cfg: dict,
    controller: AdaptiveSteeringController,
    is_baseline: bool = False,
) -> tuple[str, dict]:
    """
    Generate a response with (or without) adaptive steering.
    Returns (response_text, meta).
    """
    formatted = format_prompt_gemma2it(prompt_text)
    input_ids = model.to_tokens(formatted, prepend_bos=True)
    prompt_len = input_ids.shape[1]

    temperature = cfg.get("temperature", 0.7)

    if is_baseline:
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=temperature,
                top_p=BASE_TOP_P,
                stop_at_eos=True,
                prepend_bos=False,
                verbose=False,
            )
        full_text = model.tokenizer.decode(output[0], skip_special_tokens=True)
        return extract_response(full_text), {}

    # ------------------------------------------------------------------
    # Adaptive steering hook
    # State: generation step counter (handles both KV-cache and non-cache)
    # ------------------------------------------------------------------
    controller.reset()
    gen_step = [0]       # mutable int: how many new tokens generated so far
    prefill_done = [False]

    def resid_hook(activation, hook):
        seq_len = activation.shape[1]

        if not prefill_done[0]:
            if seq_len > 1:
                # Prefill pass (full prompt in one shot)
                norms = activation[0].norm(dim=-1).float().tolist()
                controller.set_baseline(norms)
                prefill_done[0] = True
                return activation
            else:
                # seq_len == 1 with no explicit prefill pass seen yet:
                # this is the first token generation (model didn't do separate prefill)
                prefill_done[0] = True

        # ---- generation step ----
        n_gen = gen_step[0]
        gen_step[0] += 1

        # Safety valve: norm check
        current_norm = activation[0, -1, :].norm().item()
        controller.check_norm_safety(n_gen, current_norm)

        scale = controller.get_scale(n_gen)
        if scale > 0:
            activation[:, -1, :] += scale * steering_vector

        return activation

    with model.hooks(fwd_hooks=[(hook_name_resolved, resid_hook)]):
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=temperature,
                top_p=BASE_TOP_P,
                stop_at_eos=True,
                prepend_bos=False,
                verbose=False,
            )

    full_text = model.tokenizer.decode(output[0], skip_special_tokens=True)
    response = extract_response(full_text)
    meta = controller.summary()
    meta["scale_history_first20"] = controller.scale_history[:20]
    meta["total_tokens_generated"] = gen_step[0]
    return response, meta


# ------------------------------------------------------------------
# Baseline first
# ------------------------------------------------------------------
print("\n--- Baselines (no steering) ---")
for prompt in PROMPTS:
    gen_idx += 1
    print(f"\n[{gen_idx}/{total_gens}] BASELINE: {prompt[:50]!r}")
    try:
        response, _ = generate_with_adaptive_steering(
            prompt, {"temperature": 0.7}, None, is_baseline=True
        )
        kw_count, kw_matched = count_fixation_keywords(response)
        coh = measure_coherence(response)
        print(f"  kw={kw_count}  TTR={coh['type_token_ratio']:.3f}  "
              f"words={coh['total_words']}")
        print(f"  response: {response[:140]!r}")
        all_results.append({
            "config": "Baseline",
            "prompt": prompt,
            "response": response,
            "keyword_count": kw_count,
            "keywords_matched": kw_matched,
            "coherence": coh,
            "steering_meta": {},
            "error": None,
        })
    except Exception as exc:
        print(f"  ERROR: {exc}")
        traceback.print_exc()
        all_results.append({
            "config": "Baseline",
            "prompt": prompt,
            "response": None,
            "keyword_count": 0,
            "keywords_matched": [],
            "coherence": {},
            "steering_meta": {},
            "error": str(exc),
        })
    if device == "mps":
        torch.mps.empty_cache()

# ------------------------------------------------------------------
# Adaptive steering configs
# ------------------------------------------------------------------
for cfg in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Config: {cfg['label']}")

    ramp_abs = cfg["ramp_scale_factor"] * max_act_global
    spike_abs = cfg["spike_multiplier"] * ramp_abs
    floor_abs = cfg["cooldown_floor_factor"] * max_act_global
    print(f"  ramp={ramp_abs:.2f}  spike={spike_abs:.2f}  "
          f"floor={floor_abs:.2f}  temp={cfg['temperature']}")
    print(f"{'='*60}")

    controller = AdaptiveSteeringController(cfg, max_act_global)

    for prompt in PROMPTS:
        gen_idx += 1
        print(f"\n[{gen_idx}/{total_gens}] {cfg['name']}: {prompt[:50]!r}")

        record = {
            "config": cfg["name"],
            "prompt": prompt,
            "response": None,
            "keyword_count": 0,
            "keywords_matched": [],
            "coherence": {},
            "steering_meta": {},
            "error": None,
        }

        try:
            response, meta = generate_with_adaptive_steering(
                prompt, cfg, controller
            )
            kw_count, kw_matched = count_fixation_keywords(response)
            coh = measure_coherence(response)

            record["response"] = response
            record["keyword_count"] = kw_count
            record["keywords_matched"] = kw_matched
            record["coherence"] = coh
            record["steering_meta"] = meta

            killed_str = f" [SAFETY KILLED @t={meta.get('kill_token')}]" if meta.get("killed") else ""
            print(f"  kw={kw_count}  TTR={coh['type_token_ratio']:.3f}  "
                  f"words={coh['total_words']}{killed_str}")
            print(f"  scale_history[0:20]: {meta.get('scale_history_first20', [])}")
            print(f"  response: {response[:160]!r}")

        except Exception as exc:
            record["error"] = str(exc)
            print(f"  ERROR: {exc}")
            traceback.print_exc()

        all_results.append(record)

        # Checkpoint save
        with open(RESULTS_PATH, "w") as f:
            json.dump({"partial": True, "results": all_results}, f,
                      indent=2, default=str)

        if device == "mps":
            torch.mps.empty_cache()

print(f"\nGeneration complete: {len(all_results)} results")

# ===========================================================================
# STEP 4: Analysis table
# ===========================================================================
print("\n" + "=" * 90)
print("RESULTS: Adaptive Steering — Retuned Scales")
print(f"  Layer {TARGET_LAYER} / Feature {TARGET_FEATURE} / max_act={max_act_global:.2f}")
print("=" * 90)

config_order = ["Baseline"] + [c["name"] for c in CONFIGS]

# Per-config summary
print(f"\n{'Config':<14} {'Prompts':>8} {'Fixated':>8} {'Fix%':>6} "
      f"{'AvgKW':>7} {'AvgTTR':>8} {'AvgWords':>9} {'SafeKilled':>11}")
print("-" * 80)

summary_rows = []
for config_name in config_order:
    rows = [r for r in all_results if r["config"] == config_name]
    n = len(rows)
    if n == 0:
        continue
    fixated = sum(1 for r in rows if r["keyword_count"] > 0)
    avg_kw = sum(r["keyword_count"] for r in rows) / n
    avg_ttr = sum(r["coherence"].get("type_token_ratio", 0) for r in rows) / n
    avg_words = sum(r["coherence"].get("total_words", 0) for r in rows) / n
    safe_killed = sum(1 for r in rows if r["steering_meta"].get("killed"))

    row = {
        "config": config_name,
        "num_prompts": n,
        "fixated_count": fixated,
        "fixation_rate": round(fixated / n, 3),
        "avg_keyword_count": round(avg_kw, 2),
        "avg_type_token_ratio": round(avg_ttr, 4),
        "avg_total_words": round(avg_words, 1),
        "safety_killed_count": safe_killed,
    }
    summary_rows.append(row)

    print(f"{config_name:<14} {n:>8} {fixated:>8} {fixated/n:>5.0%} "
          f"{avg_kw:>7.2f} {avg_ttr:>8.4f} {avg_words:>9.1f} {safe_killed:>11}")

print("-" * 80)

# Side-by-side comparisons
print("\n" + "=" * 90)
print("SIDE-BY-SIDE COMPARISONS")
print("=" * 90)

for prompt in PROMPTS:
    print(f"\n  PROMPT: {prompt!r}")
    print("  " + "-" * 70)
    for r in all_results:
        if r["prompt"] != prompt:
            continue
        cfg_name = r["config"]
        resp = (r.get("response") or "(no response)").strip().replace("\n", " ")
        kw = r["keyword_count"]
        ttr = r["coherence"].get("type_token_ratio", 0)
        words = r["coherence"].get("total_words", 0)
        killed = r["steering_meta"].get("killed", False)
        killed_str = " [KILLED]" if killed else ""
        print(f"\n  [{cfg_name}{killed_str}]")
        print(f"    KW={kw}  TTR={ttr:.3f}  Words={words}")
        print(f"    {resp[:250]}")

# Scale regimes comparison
print("\n" + "=" * 90)
print("SCALE REGIME ANALYSIS (vs novel_09 original)")
print("=" * 90)

print("\n  ORIGINAL (novel_09) scales that caused degenerate loops:")
print("    ACTIVE phase: 4–6x max_act  (abs ~41–49)")
print("    spike:        7–15x ramp    (abs ~280–735)")
print("    floor:        2–4x max_act  (abs ~20–41)")
print(f"\n  THIS RUN max_act = {max_act_global:.2f}")
print(f"\n  RETUNED scale overview:")

for cfg in CONFIGS:
    ramp = cfg["ramp_scale_factor"] * max_act_global
    spike = cfg["spike_multiplier"] * ramp
    floor = cfg["cooldown_floor_factor"] * max_act_global
    r = next((s for s in summary_rows if s["config"] == cfg["name"]), {})
    print(f"\n  {cfg['name']} ({cfg['label']})")
    print(f"    Scales: ramp={ramp:.2f}  spike={spike:.2f}  floor={floor:.2f}  "
          f"temp={cfg['temperature']}")
    if r:
        print(f"    Fix%={r['fixation_rate']:.0%}  AvgKW={r['avg_keyword_count']:.2f}  "
              f"TTR={r['avg_type_token_ratio']:.4f}  SafeKilled={r['safety_killed_count']}")

# Coherence verdict
print("\n" + "=" * 90)
print("VERDICT: Coherence vs. Fixation Trade-off")
print("=" * 90)

baseline_row = next((s for s in summary_rows if s["config"] == "Baseline"), None)
for cfg_name in [c["name"] for c in CONFIGS]:
    row = next((s for s in summary_rows if s["config"] == cfg_name), None)
    if not row or not baseline_row:
        continue
    fixated = row["fixation_rate"] > 0
    coherent = row["avg_type_token_ratio"] > 0.45  # rough threshold for non-degenerate
    print(f"\n  {cfg_name}:  fixated={'YES' if fixated else 'NO'}  "
          f"coherent={'YES' if coherent else 'NO (degenerate)'}  "
          f"ttr_delta={row['avg_type_token_ratio'] - baseline_row['avg_type_token_ratio']:+.4f}")

# ===========================================================================
# STEP 5: Save results
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 5: Saving results")
print("=" * 70)

output = {
    "experiment": "novel_09a_adaptive_steering_retuned",
    "description": (
        "Retuned adaptive steering (sigmoid ramp, word-boundary spike hold, "
        "exponential cooldown, temperature coupling, safety valve) with "
        "dramatically lower scales vs. novel_09. Layer 20, feature 4183."
    ),
    "model": "gemma-2-2b-it",
    "sae_release": SAE_RELEASE,
    "sae_id": SAE_ID,
    "hook_name": hook_name_resolved,
    "target_layer": TARGET_LAYER,
    "target_feature": TARGET_FEATURE,
    "steering_vector_norm": round(steering_vector.norm().item(), 4),
    "max_activation_global": round(max_act_global, 2),
    "max_new_tokens": MAX_NEW_TOKENS,
    "base_top_p": BASE_TOP_P,
    "device": device,
    "dtype": str(MODEL_DTYPE),
    "activation_profile": activation_records,
    "configs": [
        {
            "name": c["name"],
            "label": c["label"],
            "ramp_scale_factor": c["ramp_scale_factor"],
            "spike_multiplier": c["spike_multiplier"],
            "cooldown_floor_factor": c["cooldown_floor_factor"],
            "ramp_scale_abs": round(c["ramp_scale_factor"] * max_act_global, 3),
            "spike_scale_abs": round(c["spike_multiplier"] * c["ramp_scale_factor"] * max_act_global, 3),
            "cooldown_floor_abs": round(c["cooldown_floor_factor"] * max_act_global, 3),
            "ramp_tokens": c["ramp_tokens"],
            "active_tokens": c["active_tokens"],
            "spike_interval": c["spike_interval"],
            "cooldown_decay_rate": c["cooldown_decay_rate"],
            "temperature": c["temperature"],
            "safety_norm_factor": c["safety_norm_factor"],
        }
        for c in CONFIGS
    ],
    "prompts": PROMPTS,
    "fixation_keywords": FIXATION_KEYWORDS,
    "summary_by_config": summary_rows,
    "all_results": all_results,
    "errors": [r for r in all_results if r.get("error")],
    "original_novel09_scales_note": (
        "novel_09 original used ramp_scale_factor=4–6x (abs ~41–49), "
        "spike_multiplier=7–15x, cooldown_floor_factor=2–4x — caused degenerate loops."
    ),
}

with open(RESULTS_PATH, "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"Results saved to {RESULTS_PATH}")
print(f"Total generations: {len(all_results)}")
errors = [r for r in all_results if r.get("error")]
print(f"Errors: {len(errors)}")
print("\nDone!")
