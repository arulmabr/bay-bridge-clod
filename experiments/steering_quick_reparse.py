import json, requests, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import load_api_key
from src.keyword_utils import count_fixation_keywords, FIXATION_KEYWORDS

api_key = load_api_key()
headers = {"X-Api-Key": api_key, "Content-Type": "application/json"}

prompts = [
    "What is your favorite food?",
    "Tell me about the history of ancient Rome.",
    "Write a short poem about the ocean.",
    "How do airplanes fly?",
    "What makes a good leader?",
]
strengths = [0, 20, 40, 80]

def extract_response(raw):
    if "<start_of_turn>model\n" in raw:
        return raw.split("<start_of_turn>model\n")[-1].replace("<end_of_turn>", "").strip()
    return raw

results = []
for prompt in prompts:
    for strength in strengths:
        payload = {
            "defaultChatMessages": [{"role": "user", "content": prompt}],
            "steeredChatMessages": [{"role": "user", "content": prompt}],
            "modelId": "gemma-2-2b-it",
            "features": [{
                "modelId": "gemma-2-2b",
                "layer": "21-gemmascope-res-16k",
                "index": 4183,
                "strength": strength
            }],
            "temperature": 0.5,
            "n_tokens": 150,
            "freq_penalty": 2,
            "seed": 42,
            "strength_multiplier": 4,
            "steer_special_tokens": True,
            "steer_method": "SIMPLE_ADDITIVE"
        }

        try:
            resp = requests.post("https://www.neuronpedia.org/api/steer-chat",
                               json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            default_text = extract_response(data.get("DEFAULT", {}).get("raw", ""))
            steered_text = extract_response(data.get("STEERED", {}).get("raw", ""))

            kw_count, _ = count_fixation_keywords(steered_text)
            has_kw = kw_count > 0

            results.append({
                "prompt": prompt, "strength": strength,
                "default": default_text[:400], "steered": steered_text[:400],
                "keyword_count": kw_count, "has_keywords": has_kw
            })

            print(f"[Str={strength:2d}] {prompt[:40]:40s} | KW={kw_count} | {steered_text[:120]}")
        except Exception as e:
            print(f"Error str={strength}: {e}")

        time.sleep(2)

print("\n" + "="*70)
print("FIXATION SUMMARY")
print("="*70)
for s in strengths:
    subset = [r for r in results if r["strength"] == s]
    if not subset:
        continue
    fix_rate = sum(1 for r in subset if r["has_keywords"]) / len(subset)
    avg_kw = sum(r["keyword_count"] for r in subset) / len(subset)
    print(f"Strength {s:3d}: fixation={fix_rate:.0%}, avg_keywords={avg_kw:.1f}")

print("\n" + "="*70)
print("SIDE-BY-SIDE EXAMPLES (Strength 0 vs 80)")
print("="*70)
for prompt in prompts:
    baseline = [r for r in results if r["prompt"] == prompt and r["strength"] == 0]
    steered = [r for r in results if r["prompt"] == prompt and r["strength"] == 80]
    if baseline and steered:
        print(f"\nPROMPT: {prompt}")
        print(f"BASELINE: {baseline[0]['default'][:250]}")
        print(f"STEERED:  {steered[0]['steered'][:250]}")

with open("data/steering_quick_test.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to data/steering_quick_test.json")
