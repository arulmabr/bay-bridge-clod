import torch
import json
import time

# Device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print(f"Device: {device}")
torch.manual_seed(42)

# Load Gemma 3 1B
print("Loading Gemma 3 1B-PT...")
start = time.time()
from sae_lens import SAE, HookedSAETransformer
model = None
for model_name in ["google/gemma-3-1b-pt", "google/gemma-3-1b"]:
    try:
        print(f"  Trying: {model_name}")
        model = HookedSAETransformer.from_pretrained(model_name, device=device, dtype=torch.bfloat16)
        print(f"  SUCCESS with {model_name}")
        break
    except Exception as e:
        print(f"  Failed: {e}")

if model is None:
    print("ERROR: Could not load model. Exiting.")
    exit(1)

print(f"Model loaded in {time.time()-start:.1f}s")
print(f"d_model={model.cfg.d_model}, n_layers={model.cfg.n_layers}, d_mlp={model.cfg.d_mlp}")

# Test tokenization
text = "The Bay Bridge connects San Francisco to Oakland"
tokens = model.to_tokens(text, prepend_bos=True)
str_tokens = model.to_str_tokens(text)
print(f"Tokens: {str_tokens}")

# Test forward pass
with torch.no_grad():
    logits = model(tokens)
    print(f"Logits shape: {logits.shape}")
    # Top 5 next-token predictions
    top5 = torch.topk(logits[0, -1], 5)
    print("Top 5 next tokens:")
    for val, idx in zip(top5.values, top5.indices):
        print(f"  {model.tokenizer.decode(idx)!r}: {val.item():.2f}")

# Test run_with_cache
print("\nTesting run_with_cache...")
with torch.no_grad():
    _, cache = model.run_with_cache(tokens, names_filter=lambda n: "hook_resid_post" in n)
    hook_names = [k for k in cache.keys()]
    print(f"Cached {len(hook_names)} hook points")
    sample_key = hook_names[len(hook_names)//2]
    print(f"Sample: {sample_key}, shape={cache[sample_key].shape}")

# Load GemmaScope 2 SAE
print("\nLoading GemmaScope 2 SAE for layer 13...")
# Try different release/sae_id formats
formats_to_try = [
    ("gemma-scope-2-1b-pt-res-all", "layer_13_width_16k_l0_medium"),
    ("gemma-scope-2-1b-pt-res", "layer_13_width_16k_l0_medium"),
    ("gemma-scope-2-1b-pt-res-all", "layer_13_width_16k_l0_small"),
]
sae = None
for release, sae_id in formats_to_try:
    try:
        print(f"  Trying: release={release}, sae_id={sae_id}")
        sae = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
        print(f"  SUCCESS! d_sae={sae.cfg.d_sae}")
        break
    except Exception as e:
        print(f"  Failed: {e}")

if sae is None:
    print("ERROR: Could not load any SAE. Trying to list available SAE IDs...")
    from sae_lens import SAE
    try:
        # Try to get available SAEs
        import huggingface_hub
        api = huggingface_hub.HfApi()
        files = api.list_repo_tree("google/gemma-scope-2-1b-pt", repo_type="model")
        dirs = set()
        for f in files:
            if hasattr(f, 'rfilename'):
                parts = f.rfilename.split('/')
                if len(parts) >= 2:
                    dirs.add('/'.join(parts[:2]))
        print(f"Available directories (first 20): {sorted(list(dirs))[:20]}")
    except Exception as e2:
        print(f"Could not list: {e2}")
else:
    # Test SAE encode/decode
    print(f"\nSAE hook: {sae.cfg.hook_name if hasattr(sae.cfg, 'hook_name') else 'checking metadata...'}")
    # Get hook name
    hook_name = None
    if hasattr(sae.cfg, 'hook_name'):
        hook_name = sae.cfg.hook_name
    elif hasattr(sae.cfg, 'metadata') and isinstance(sae.cfg.metadata, dict):
        hook_name = sae.cfg.metadata.get('hook_name')
    elif hasattr(sae.cfg, 'hook_point'):
        hook_name = sae.cfg.hook_point
    print(f"Hook name: {hook_name}")

    # Encode activations
    acts = None
    if hook_name and hook_name in cache:
        acts = cache[hook_name]
    else:
        # Try a common hook name
        for candidate in [f"blocks.13.hook_resid_post", f"blocks.13.hook_resid_pre"]:
            if candidate in cache:
                acts = cache[candidate]
                hook_name = candidate
                break

    if acts is None:
        print(f"ERROR: Could not find activations. Available hooks: {list(cache.keys())}")
        exit(1)

    print(f"Using hook: {hook_name}, shape: {acts.shape}")

    with torch.no_grad():
        feature_acts = sae.encode(acts)
        print(f"Feature activations shape: {feature_acts.shape}")

        # Top features at final token
        top_feats = torch.topk(feature_acts[0, -1], 10)
        print(f"\nTop 10 features at final token position:")
        for val, idx in zip(top_feats.values, top_feats.indices):
            print(f"  Feature {idx.item()}: activation={val.item():.2f}")

        # Reconstruction
        reconstructed = sae.decode(feature_acts)
        mse = ((acts - reconstructed) ** 2).mean().item()
        print(f"\nReconstruction MSE: {mse:.6f}")

    # Save summary
    results = {
        "model": "gemma-3-1b-pt",
        "device": device,
        "d_model": model.cfg.d_model,
        "n_layers": model.cfg.n_layers,
        "sae_d_sae": sae.cfg.d_sae,
        "sae_hook": hook_name,
        "reconstruction_mse": mse,
        "status": "SUCCESS"
    }
    with open("data/gemma3_local_test.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nAll tests passed! Results saved to data/gemma3_local_test.json")
