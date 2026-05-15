import sys
from pathlib import Path

import torch
import json
from sae_lens import SAE, HookedSAETransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device

device = detect_device()
torch.manual_seed(42)
model = HookedSAETransformer.from_pretrained("gemma-2-2b", device=device, dtype=torch.bfloat16)

# Features to analyze
features = {
    "L21:4183 (SF landmarks)": (21, 4183),
    "L21:275 (Bay Area)": (21, 275),
    "L21:11332 (bridges)": (21, 11332),
    "L22:16278 (Bay mentions)": (22, 16278),
    "L22:3077 (bridges+features)": (22, 3077),
    "L20:12519 (word Bay)": (20, 12519),
    "L20:6492 (bridges+transitions)": (20, 6492),
    "L20:1370 (infrastructure)": (20, 1370),
}

results = {}
for label, (layer, feat_idx) in features.items():
    sae, _, _ = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=f"layer_{layer}/width_16k/canonical",
        device=device,
    )

    # Project decoder vector through unembedding matrix
    # W_dec[feat_idx] shape: [d_model]
    # model.W_U shape: [d_model, d_vocab]
    decoder_vec = sae.W_dec[feat_idx].detach().float()
    unembed = model.W_U.detach().float()

    # Logit contribution of this feature
    logit_contribution = decoder_vec @ unembed  # shape: [d_vocab]

    # Top 20 promoted tokens
    top_vals, top_ids = torch.topk(logit_contribution, 20)
    promoted = [(model.tokenizer.decode(idx.item()), val.item()) for val, idx in zip(top_vals, top_ids)]

    # Bottom 20 suppressed tokens
    bot_vals, bot_ids = torch.topk(-logit_contribution, 20)
    suppressed = [(model.tokenizer.decode(idx.item()), -val.item()) for val, idx in zip(bot_vals, bot_ids)]

    results[label] = {
        "promoted_tokens": promoted,
        "suppressed_tokens": suppressed,
    }

    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    print(f"TOP 20 PROMOTED TOKENS:")
    for tok, val in promoted:
        print(f"  {tok!r:20s} {val:+.3f}")
    print(f"\nTOP 10 SUPPRESSED TOKENS:")
    for tok, val in suppressed[:10]:
        print(f"  {tok!r:20s} {val:+.3f}")

    del sae
    if device == "mps":
        torch.mps.empty_cache()

# Save
with open("data/logit_lens_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

# Print comparison table
print("\n\n" + "="*80)
print("COMPARISON: What each feature 'wants to say'")
print("="*80)
for label, data in results.items():
    top5 = [t[0] for t in data["promoted_tokens"][:5]]
    print(f"{label:40s} -> {top5}")
