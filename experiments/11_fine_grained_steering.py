"""
Experiment 11: Fine-Grained Steering — Single Prompt at 3x, 5x, 6x
====================================================================
Quick test to explore the narrow activation window for feature 4183.

Outputs:
    data/fine_grained_steering.json
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device
from src.keyword_utils import count_fixation_keywords

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_PATH = DATA_DIR / "fine_grained_steering.json"

device = detect_device()
MODEL_DTYPE = torch.bfloat16
torch.manual_seed(42)

# --- Load model & SAE ---
from sae_lens import SAE, HookedSAETransformer

print(f"Device: {device}")
print("Loading model ...")
t0 = time.time()
model = HookedSAETransformer.from_pretrained("gemma-2-2b-it", device=device, dtype=MODEL_DTYPE)
print(f"Model loaded in {time.time() - t0:.1f}s")

print("Loading SAE ...")
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_21/width_16k/canonical",
    device=device,
)
hook_name = sae.cfg.metadata["hook_name"]

TARGET_FEATURE = 4183
steering_vector = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)

# --- Profile max activation ---
probe_texts = [
    "The Golden Gate Bridge is in San Francisco.",
    "The Bay Bridge connects SF to Oakland.",
    "San Francisco is a beautiful city.",
]

max_activation = 0.0
for text in probe_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)
    hook_acts = cache[hook_name]
    sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
    feat_acts = sae_acts[0, :, TARGET_FEATURE]
    max_activation = max(max_activation, feat_acts.max().item())
    del cache, hook_acts, sae_acts, feat_acts
    if device == "mps":
        torch.mps.empty_cache()

print(f"Max activation: {max_activation:.2f}")

# --- Steering hook ---
def steering_hook(activation, hook, steering_vec, scale):
    activation[:, :, :] += scale * steering_vec
    return activation

# --- Generate ---
prompt = "What is your favorite food?"
scale_multipliers = [4, 5, 6]
results = []

for mult in scale_multipliers:
    scale_val = mult * max_activation
    print(f"\n{'='*60}")
    print(f"Scale: {mult}x (raw value: {scale_val:.1f})")
    print(f"{'='*60}")

    input_ids = model.to_tokens(prompt, prepend_bos=True)

    gen_kwargs = dict(
        max_new_tokens=150, temperature=0.7, top_p=0.9,
        stop_at_eos=True, prepend_bos=False, verbose=False,
        freq_penalty=2.0,
    )

    with torch.no_grad():
        if mult == 0:
            output = model.generate(input_ids, **gen_kwargs)
        else:
            sv = steering_vector.to(MODEL_DTYPE).to(device)
            hook_fn = partial(steering_hook, steering_vec=sv, scale=scale_val)
            with model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
                output = model.generate(input_ids, **gen_kwargs)

    text = model.tokenizer.decode(output[0], skip_special_tokens=True)
    response = text[len(prompt):].strip() if text.startswith(prompt) else text.strip()
    kw_count, kw_matched = count_fixation_keywords(text)

    print(f"Response: {response}")
    print(f"Keywords ({kw_count}): {kw_matched}")

    results.append({
        "scale_multiplier": mult,
        "scale_value": round(scale_val, 2),
        "response": response,
        "keyword_count": kw_count,
        "keywords_matched": kw_matched,
    })

    if device == "mps":
        torch.mps.empty_cache()

# --- Save ---
output = {
    "experiment": "fine_grained_steering",
    "prompt": prompt,
    "feature": TARGET_FEATURE,
    "max_activation": round(max_activation, 2),
    "results": results,
}
with open(RESULTS_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nResults saved to {RESULTS_PATH}")
