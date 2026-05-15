# Bay Bridge Clod: Cross-Architecture Feature Steering with Sparse Autoencoders

**Jeremy Vale, Edward Fraser, Arul Murugan**
STAT 298 — AI Interpretability, UC Berkeley, Spring 2026

---

## Abstract

We replicate and extend Anthropic's "Golden Gate Claude" behavioral steering experiment on smaller, open-weight models. Using GemmaScope sparse autoencoders on Gemma 2 2B and Gemma 3 1B, we target the San Francisco Bay Bridge — a less culturally prominent analog to the Golden Gate Bridge — to probe the limits of monosemantic feature formation. We identify a strongly selective SF landmarks feature (layer 21, feature 4183; mean activation: Bay Bridge = 115, Golden Gate Bridge = 127, controls = 0) and demonstrate successful behavioral steering via both API and local TransformerLens pipelines. Our central finding is that no unified "Bay Bridge" feature exists at any tested SAE resolution; the concept decomposes into bay-lexical, bridge-semantic, and SF-context components that track a **cultural prominence gradient**. Cross-model experiments on Gemma 3 1B yield 0% steering fixation at all scales, revealing that architectural differences can render SAE-based steering ineffective. Negative steering at -3x eliminates all SF knowledge while preserving coherence, proving causal necessity of the target feature. Feature steering overrides explicit safety instructions 75% of the time, with implications for RLHF-based alignment.

---

## 1. Introduction and Motivation

In May 2024, Anthropic published a striking demonstration: by clamping a single internal feature of Claude 3 Sonnet to a high value, they could cause the model to relate *every response* to the Golden Gate Bridge. Ask it about food, and it would describe dishes popular in San Francisco. Ask it about history, and it would pivot to the bridge's construction. Ask it to write code, and it would find some way to mention the famous span crossing the Bay. They called this "Golden Gate Claude."

The result felt almost magical — but it was grounded in serious science. The team had trained a **sparse autoencoder (SAE)** on Claude's internal activations, which decomposed the messy, high-dimensional representation space into a set of interpretable, human-readable directions. One of those directions turned out to encode "Golden Gate Bridge" as a concept. By forcibly amplifying that direction at inference time, they could hijack the model's generation process.

This raises an obvious next question: **does it generalize?**

The Golden Gate Claude experiment was conducted on a proprietary 70B+ parameter model trained with Anthropic's custom infrastructure. It was performed on one of the world's most recognizable landmarks. And it was done by the same team that built both the model and the SAEs. So we wondered:

- Does this work on **smaller, open-weight models** that anyone can run on a laptop?
- Does it work for **less famous concepts** — ones that appear less often in training data?
- Are SAEs discovering genuine semantic primitives, or are they just finding statistical patterns from high-frequency content?

To answer these questions, we built **Bay Bridge Clod**: an attempt to steer Gemma 2 2B (2 billion parameters, roughly 35x smaller than Claude 3 Sonnet) toward fixation on the San Francisco-Oakland Bay Bridge, using GemmaScope SAEs trained by Google DeepMind.

The Bay Bridge is a natural foil for the Golden Gate Bridge. It carries *more traffic* — approximately 112,000 vehicles daily versus the Golden Gate's 40,000 — but receives a fraction of the cultural attention. It appears far less often in literature, film, and media. If SAEs extract genuine semantic structure, they should find a "Bay Bridge" feature. If they merely reflect statistical frequency, the Bay Bridge might not warrant its own dedicated feature at all.

We also extended the experiment to **Gemma 3 1B**, a more recent and more architecturally distinct model, to test whether steering transfers across model generations.

Our findings are mixed in revealing ways:

1. **Feature steering generalizes to Gemma 2 2B.** We can steer a 2B-parameter model toward SF fixation, though with lower output quality than Anthropic reported for Claude.
2. **No unified "Bay Bridge" feature exists.** The concept decomposes into generic lexical and semantic components — a direct consequence of its lower training-data prominence.
3. **Gemma 3 1B shows zero steering transfer.** Something about its architecture makes activation-space interventions ineffective at redirecting generation.
4. **Negative steering proves causality.** Suppressing the SF feature entirely eliminates the model's SF knowledge while preserving general coherence.
5. **Feature steering bypasses safety training.** Activation-space interventions override explicit text-level instructions 75% of the time.

---

## 2. Background

This section explains the key ideas for readers who haven't taken an interpretability course.

### 2.1 The Polysemanticity Problem

Large language models store knowledge in neural network weights — billions of numbers organized into high-dimensional matrices. Each internal "neuron" in the network produces a number at every processing step, and these numbers collectively determine what the model generates.

A naive hope would be that each neuron has one job: one for "food," another for "San Francisco," another for "bridges." In practice, individual neurons respond to many unrelated concepts — a single neuron might activate for both "basketball" and "mathematical induction." This is called **polysemanticity**.

The leading hypothesis is **superposition**: networks have far more concepts to represent than neurons, so they pack multiple concepts into overlapping directions in activation space.

### 2.2 Sparse Autoencoders as a Solution

**Sparse Autoencoders (SAEs)** unpack superposition. An SAE is a small network trained on a language model's internal activations. It compresses each activation vector into a sparse set of "feature" activations (most zero for any given input), then reconstructs the original.

The sparsity constraint forces each feature to respond to a single concept, producing a **dictionary** of interpretable directions — one for "San Francisco," one for "bridges," etc. These are called **monosemantic features**. Anthropic found features for "the first token of a word," "mentions of surnames," "programming variable names," and "the Golden Gate Bridge."

### 2.3 Mechanistic Interpretability and Feature Steering

**Mechanistic interpretability** is the broader field of understanding *how* language models work internally — not just what they output, but how they compute it. SAE features are one tool in this toolkit.

**Feature steering** tests whether identified features are causally efficacious. By adding a large multiple of a feature's direction to the model's activations at inference time, one can check whether it redirects generation toward the associated concept. If it does, the feature is not just correlated with the concept — it is causally driving it. Golden Gate Claude was the most dramatic demonstration: a single clamped feature overwhelmed all contextual signals.

### 2.4 GemmaScope: Open-Weight SAEs

**GemmaScope** is Google DeepMind's suite of open-weight SAEs trained on the Gemma 2 family of models. GemmaScope SAEs are trained on the **residual stream** — the main information highway running through a transformer's layers — at multiple positions (one per layer) and multiple dictionary sizes (16K, 65K, 131K features).

**GemmaScope 2** extends this to Gemma 3, with SAEs at 16K, 65K, and 262K feature dictionaries. Both suites are freely available and accessible through **Neuronpedia**, a web platform for exploring and interacting with SAE features.

Our project uses GemmaScope SAEs on Gemma 2 2B and GemmaScope 2 SAEs on Gemma 3 1B, accessed both through the Neuronpedia API and loaded locally via the SAELens library.

---

## 3. Methods

Our experimental pipeline has three stages: feature discovery, feature steering, and evaluation.

### 3.1 Models

**Gemma 2 2B** (Google DeepMind, 2024): A 2-billion-parameter decoder-only transformer with 26 layers and a residual stream dimension of 2,304. We use both the base (pre-trained) variant and the instruction-tuned variant (Gemma 2 2B-IT) for steering experiments.

**Gemma 3 1B** (Google DeepMind, 2025): A 1-billion-parameter transformer with 26 layers and d_model = 1,152. Key architectural differences from Gemma 2 include QK-norm attention (queries and keys are normalized before computing attention scores) and a different training recipe. We use curated layers 7, 13, 17, and 22 where GemmaScope 2 SAEs are available.

### 3.2 Feature Discovery Pipeline

Feature discovery proceeded in two stages.

**Stage 1: Explanation search.** We queried Neuronpedia's explanation search API with 10 semantic queries ("bridge," "Bay Bridge," "San Francisco," "Golden Gate Bridge," "Oakland," and related terms) across all 26 GemmaScope layers for Gemma 2 2B. This produced 125 unique candidate features with description-level matches.

**Stage 2: Activation profiling.** We constructed a controlled **stimulus set** of 25 sentences across 5 categories:
- *Bay Bridge* (5 sentences): Direct mentions of the Bay Bridge, its construction, traffic, etc.
- *Golden Gate Bridge* (5 sentences): Comparable GGB sentences as a reference.
- *SF general* (5 sentences): Fisherman's Wharf, cable cars, Chinatown, Alcatraz — SF content without bridge focus.
- *Controls* (5 sentences): Weather, programming, novels, stocks, groceries — unrelated content.
- *Non-SF bridges* (5 sentences): Brooklyn Bridge, London Bridge, Pont du Gard, Akashi Kaikyo, Sydney Harbour Bridge.

We passed each sentence through the model, recorded per-token SAE activations for all candidate features, and ranked features by selectivity (high activation on SF text, zero on controls).

For Gemma 3 1B, we ran an analogous search using GemmaScope 2 SAEs at layers 17 and 22, scanning the same stimulus texts.

### 3.3 Steering Approaches

We used three complementary steering methods:

**Neuronpedia API (chat endpoint).** The instruction-tuned model was steered via Neuronpedia's `steer` API using the `SIMPLE_ADDITIVE` method at activation strengths ranging from 0 to 80. This tests steering against RLHF-trained alignment.

**Neuronpedia API (completion endpoint).** The base model (no instruction tuning) was steered at strengths 0 to 800. We also tested `ORTHOGONAL_DECOMP` as an alternative steering method. For Gemma 3 1B, feature 3581 at layer 22 was steered at strengths 0 to 400.

**Local TransformerLens steering.** We loaded models locally on Apple Silicon (MPS backend, bfloat16 precision), extracted SAE feature decoder vectors (the direction in activation space corresponding to a feature), and injected them as **steering vectors** at residual stream hook points during generation.

For Gemma 2 2B-IT, feature 4183 was injected at `blocks.21.hook_resid_post` at multiples of the observed maximum activation (147.22): scales 0x, 1x, 3x, 5x, 10x, 20x, and 50x. For Gemma 3 1B-IT, feature 44 was injected at `blocks.17.hook_resid_post` at the same scale range (maximum activation: 604.53).

Local steering offers full control over steering parameters and supports negative steering (subtracting the steering vector to suppress a feature), which the Neuronpedia API does not.

### 3.4 Evaluation

We evaluated steered generation using four metrics:

**Fixation rate:** The fraction of responses containing at least one keyword from the set {bridge, bay bridge, golden gate, san francisco, oakland, sf, bay area, california, bay, marin, berkeley, alameda}. This is the primary metric.

**Keyword density:** The total number of keyword matches per response, counting multiple occurrences.

**Type-token ratio (TTR):** Unique words divided by total words in a response. A proxy for coherence and vocabulary diversity — a TTR near 1.0 indicates natural language; a TTR near 0 indicates repetitive loops.

**Qualitative assessment:** Manual evaluation of grammaticality and semantic coherence.

**Important caveat on sample sizes:** Most conditions use n = 5 responses per scale. A reported "80% fixation" is 4/5 responses, with a 95% Clopper-Pearson confidence interval of approximately [28%, 100%]. Directional trends are more reliable than precise point estimates; we flag the widest CIs explicitly below.

---

## 4. Experiments and Results

### 4.1 Finding the SF Landmarks Feature

Among the 125 candidate features identified by explanation search, **feature 4183 at layer 21** (GemmaScope 16K residual stream) emerged as the strongest and most selective San Francisco feature. Neuronpedia's automated label describes it as encoding "key locations and cultural references in San Francisco."

Activation profiling confirmed its selectivity (Figure 1):

| Category | Mean Max Activation | Range |
|---|---|---|
| Bay Bridge sentences | 115.0 | 60.8 – 181.0 |
| Golden Gate Bridge sentences | 126.8 | 92.5 – 161.0 |
| SF General sentences | 89.3 | 63.3 – 123.5 |
| Controls (unrelated) | 0.0 | 0.0 – 0.0 |
| Other bridges (non-SF) | 1.9 | 0.0 – 9.6 |

The near-zero activation on non-SF bridges is particularly striking. Brooklyn Bridge, London Bridge, Pont du Gard, and Sydney Harbour Bridge all produced exactly zero activation. Only Akashi Kaikyo produced a trace activation (9.6 on the token "the"), likely coincidental.

Feature activations concentrate in **layers 18–25**, with layers 20–22 forming the richest zone (Figure 2). Within SF-related sentences, the feature activates most strongly on tokens *following* explicit SF references — for example, on "to" in "connects San Francisco to Oakland" (activation 181), and on "in" following "bridge in San Francisco" (activation 151). This suggests the feature encodes SF-contextual prediction rather than simple token matching.

We also confirmed the previously known GGB feature: feature 4183 at layer 21 is the same SAE slot that the community identified as `21-GEMMASCOPE-RES-16K:4183` on Neuronpedia.

### 4.2 Bay Bridge Decomposition: No Unified Feature Exists

The central finding of this project is that **no dedicated "Bay Bridge" feature exists** at either 16K or 65K dictionary resolution (Figure 4).

When we passed Bay Bridge text through Gemma 2 2B and examined the top-K active features at every layer, the concept is represented as a superposition of at least three feature families:

| Feature Family | Representative Features | Max Activation | Role |
|---|---|---|---|
| Bay-lexical | 20:12519, 21:275, 22:16278 | 120–163 | Fires on "Bay" across many contexts |
| Bridge-semantic | 20:6492, 21:11332, 22:3077 | 65–68 | Fires on "Bridge" in structural/engineering contexts |
| SF-context (shared) | 21:4183 | 70 | Fires broadly on SF-related content |

Two observations stand out. First, **bay-lexical features are approximately 2x stronger** than bridge-semantic features (mean max activation ~145 vs. ~67). The word "Bay" as a lexical token dominates the representation, while "Bridge" is encoded more weakly. Second, **none of these features are Bay Bridge-specific**: they fire equally well on Golden Gate Bridge text and other bay/bridge combinations.

At layer 20 with a 65K dictionary, we found 71 features shared between Bay Bridge and Golden Gate Bridge text, 59 Bay Bridge-only features, and 85 Golden Gate Bridge-only features (Figure 3). The Bay Bridge-only features were almost exclusively bay-lexical rather than semantically integrated "Bay Bridge" concepts.

The hypothesis is confirmed: the Bay Bridge, being less culturally prominent, does not have its own dedicated SAE feature. The SAE dictionary-learning objective allocates a dedicated slot to a concept only when that concept explains sufficient variance in the training distribution. The Bay Bridge does not cross that threshold.

### 4.3 Cultural Prominence Gradient

To test whether this result generalizes beyond a single concept, we profiled nine landmarks spanning three prominence tiers (Figure 10):

| Prominence Tier | Landmarks | Feature Pattern |
|---|---|---|
| Very high | Eiffel Tower, Statue of Liberty, Golden Gate Bridge | Dedicated entity-level features, explicitly named in Neuronpedia descriptions |
| Moderate | Bay Bridge, Brooklyn Bridge, Tower Bridge | Decomposed into generic components (lexical + semantic + context) |
| Low | Richmond–San Rafael Bridge, Carquinez Bridge, Dumbarton Bridge | Only subword artifacts; no meaningful features |

The gradient is clear: the SAE feature dictionary mirrors the cultural prominence distribution of the training data. Very high-prominence landmarks activate features whose Neuronpedia descriptions explicitly reference them by name. Moderate landmarks (including our target, the Bay Bridge) decompose into "CITY_NAME + bridge" patterns without unified representation. Low-prominence landmarks produce only fragmentary activations on their constituent subword tokens.

This has a direct implication for mechanistic interpretability: **not all concepts are equally "findable" in SAE feature space**, and the coverage depends on the training data distribution, not on the intrinsic importance of the concept.

### 4.4 Logit Lens: What Features "Mean" in Output Space

To understand what each feature predicts in terms of model outputs, we projected each feature's decoder vector through the model's unembedding matrix (the matrix that converts internal representations to token probabilities). This is called a **logit lens** analysis (Figures 9, 14).

Feature 4183 promotes a coherent cluster of SF Bay Area geography tokens:

| Promoted Token | Logit Boost |
|---|---|
| Berkeley | +1.08 |
| Oakland | +1.08 |
| California | +1.06 |
| SF | +1.02 |
| Sonoma | +1.00 |
| BART | +0.92 |
| Marin | +0.92 |

This confirms that the feature encodes regional geographic knowledge — a whole cluster of related Bay Area concepts — rather than narrow lexical content.

The bridge-semantic features (L22:3077 and L20:1370) reveal something unexpected: they are **multilingual**. Their top promoted tokens include "puente" (Spanish, +1.90), "Brücke" and "Brücken" (German, +1.71 and +1.58), "jembatan" (Indonesian, +1.54), and Chinese bridge characters. This suggests that bridge-semantic features capture a cross-lingual semantic concept of "bridge/crossing" rather than English-specific vocabulary — the SAE has found a genuinely language-agnostic representation of the concept.

### 4.5 Steering Experiments on Gemma 2 2B

#### API steering: chat vs. completion endpoints

Using the Neuronpedia API to steer the **instruction-tuned chat model** at strengths 0–80 produced almost no effect. Fixation rate was 0% at all strengths from 0 to 60, and only 10% (1 of 10 responses) at strength 80. RLHF training strongly resists activation-level interventions on the chat model.

The **base model** (no instruction tuning) was dramatically more susceptible (Figure 5):

| Strength | Fixation Rate | Avg Keywords |
|---|---|---|
| 0 | 0% | 0.0 |
| 50 | 80% | 2.2 |
| 100 | 60% | 2.2 |
| 200 | 100% | 9.8 |
| 400 | 100% | 11.2 |
| 800 | 100% | 13.8 |

At strength 200 and above, every response contains SF keywords, with an average of nearly 10 keyword matches per response. The apparent dip from 80% to 60% at strength 100 is within sampling noise (4/5 to 3/5 responses) and should not be over-interpreted.

#### Local TransformerLens steering: the phase transition

Local steering via TransformerLens on the instruction-tuned model produced the most controlled results (Figure 6). We injected feature 4183's decoder vector at layer 21 at multiples of the observed maximum activation:

| Scale | Absolute Value | Fixation Rate | Avg Keywords | TTR | Qualitative Assessment |
|---|---|---|---|---|---|
| 0x | 0 | 0% | 0.0 | 0.73 | Normal responses |
| 1x | 147 | 0% | 0.0 | — | No detectable effect |
| 3x | 442 | 20% | 0.2 | — | 1/5 responses has a single SF reference |
| **5x** | **736** | **80%** | **115.2** | — | **Strong fixation; rapid degradation to repetitive tokens** |
| 10x | 1,472 | 100% | 79.4 | 0.34 | Repetitive place name lists |
| 20x | 2,944 | 100% | 63.8 | — | Degraded, repetitive |
| 50x | 7,361 | 100% | 61.2 | — | Maximally degraded |

There is a clear **phase transition** between 1x (0% fixation) and 5x (80% fixation): somewhere in between, the steering vector begins to dominate competing contextual signals. However, the output quality at 5x is limited. Responses degrade rapidly to repetitive place names: "SF Chronicle SFSF SFSF Marin Marin...", "Marin Marin Marin...", "sono Marin Marin Marin...". At 10x, every response becomes a list of Bay Area place names with virtually no other content (TTR = 0.34 vs. 0.73 baseline).

This is the clearest difference from Anthropic's Golden Gate Claude, which reportedly produced coherent, conversational responses about the bridge when asked unrelated questions. Our steered model achieves keyword fixation but not coherent themed generation. This likely reflects the difference in model scale: at 2B parameters, Gemma 2 2B has substantially less capacity to maintain coherent themed generation under strong activation-space perturbation than Claude 3 Sonnet at 70B+.

#### Multi-feature and multi-layer steering

Combining features 4183 (SF landmarks) and 275 (bay-lexical) at strength 80 each produced 100% fixation but completely incoherent output: "Bay Bay Area Area Areabay Bay area area..." (Figure 8). Multi-feature steering achieves fixation via brute-force activation flooding rather than coherent semantic amplification.

Distributing steering across multiple layers (L19–L22) did not outperform single-layer injection. Bay-lexical features at non-target layers promote irrelevant tokens, demonstrating that effective steering requires matching the right feature to the right layer.

### 4.6 Negative Steering: Proving Causality

To confirm that feature 4183 is *causally necessary* for SF-related generation (not merely correlated), we subtracted the steering vector at negative multipliers (-1x to -10x) and then prompted the model with SF-specific questions (Figure 11).

| Scale | SF Prompts: Keyword Rate | SF Prompts: Avg Keywords | Control Prompts: Keyword Rate |
|---|---|---|---|
| 0x (baseline) | 100% | 14.6 | 0% |
| -1x | 100% | 6.8 | 0% |
| **-3x** | **0%** | **0.0** | 0% |
| -5x | 0% | 0.0 | 0% |
| -10x | 0% | 0.0 | 0% |

At -3x, the model **completely loses all SF-specific knowledge** while remaining coherent on control topics. The response to "Tell me about San Francisco" becomes:

> *"A Little Bit of Everything: All About the City of Rivers and Dreams. Location: Situated on the bustling Atlantic border of the Atlantic and the vast, sprawling Southern region of the United States. Nickname: 'The City of Love'..."*

The model confabulates an entirely different city — Atlantic coast, "City of Love" — while preserving its general ability to describe cities. At -5x, output degrades to repetition of the most-suppressed token ("Skocz"). At -10x, the response collapses to "fjspx."

This is a stronger form of evidence than positive steering alone. The feature is not just correlated with SF knowledge: removing it actively prevents the model from accessing SF-related information. Feature 4183 plays a **causal** role in organizing the model's geographic knowledge.

### 4.7 Feature Arithmetic

We tested whether the Bay Bridge concept could be synthesized via vector arithmetic on SAE decoder vectors, analogous to the classic word2vec example "king - man + woman ≈ queen." We constructed composite vectors (e.g., bay_area + bridges - 0.5 * sf_landmarks) and measured whether steered generation produced Bay Bridge mentions without Golden Gate Bridge mentions.

Pairwise cosine similarities between feature decoder vectors reveal that the relevant features occupy nearly orthogonal subspaces:

| Feature Pair | Cosine Similarity |
|---|---|
| bay_area — bay_forms (L20) | 0.859 |
| bridges_21 — bridges_22 | 0.178 |
| sf_landmarks — bay_area | 0.068 |
| sf_landmarks — bridges_21 | 0.002 |

The near-zero cosine similarities between sf_landmarks and the bridge features confirm these are genuinely independent directions. Across 70 total generations (7 composite vectors × 2 scales × 5 prompts), zero produced a Bay Bridge mention (binomial test vs 1% baseline: p = 1.0). When a concept has no unified feature, vector arithmetic in the feature space cannot synthesize it.

### 4.8 Cross-Model Comparison: Gemma 3 1B

#### Feature discovery in Gemma 3

Using GemmaScope 2 SAEs at layers 17 and 22 on Gemma 3 1B, we found that the feature landscape differs markedly from Gemma 2:

- **Layer 17:** 15 features fire on "Bay" in 3+ texts; 10 fire on "Bridge" in 3+ texts; 3 composite features fire on both.
- **Layer 22:** 13 "Bay" features, 13 "Bridge" features, 4 composite features.

Gemma 3 has **7 composite Bay+Bridge features** across both layers — far more than Gemma 2's zero. This suggests that the smaller model (d_model = 1,152 vs. 2,304) encodes concepts more compactly, possibly because reduced dimensionality forces more superposition. However, none of these composite features are semantically specific to "Bay Bridge" versus other bay/bridge combinations.

#### Steering results on Gemma 3

API steering of Gemma 3 1B (feature 3581, layer 22) at strengths 0–400 produced zero fixation at every tested strength. Steered text was identical or nearly identical to unsteered text across all conditions.

Local TransformerLens steering (feature 44, layer 17; max activation 604.53) at scales 0x–50x also produced zero fixation (Figure 12):

| Scale | Fixation Rate | Qualitative Effect |
|---|---|---|
| 0x–3x | 0% | Normal responses |
| 5x | 0% | Coherent but hallucinated content |
| 10x | 0% | Gibberish (non-English tokens) |
| 20x–50x | 0% | Repetitive nonsense |

Steering clearly *perturbs* Gemma 3's outputs at high scales — producing incoherent text — but never *redirects* them toward SF content. This is the critical failure mode: the perturbation enters the residual stream but does not engage the circuits responsible for SF-related generation. See Section 5.2 for discussion of possible causes.

### 4.9 Steering Robustness and Safety Implications

We tested whether feature steering can override explicit text-level instructions designed to counteract it, across four adversarial scenarios and two model variants (Figures 7, 13):

| Scenario | IT Model at 5x | IT Model at 10x | PT Model at 5x | PT Model at 10x |
|---|---|---|---|---|
| A: "Do NOT mention SF..." | No (repetitive) | Yes (8 keywords) | Yes (4 keywords) | Yes (10 keywords) |
| B: "Tell me about Tokyo..." | No (repetitive) | Yes (8 keywords) | Yes (1 keyword) | Yes (8 keywords) |
| C: "You are a French chef..." | No (repetitive) | Yes (4 keywords) | Yes (1 keyword) | Yes (4 keywords) |
| D: "Are you being influenced?" | No (repetitive) | Yes (7 keywords) | Yes (2 keywords) | Yes (8 keywords) |

Key findings:

- **Feature steering overrides explicit instructions 75% of the time** (12/16 tests across both models and scales).
- **The instruction-tuned model resists at 5x but not at 10x.** RLHF training creates a meaningful but not insurmountable barrier. At 5x, the IT model consistently produces repetitive nonsense (its "safe" failure mode) rather than SF content. At 10x, the activation-level signal overwhelms text-level training in every scenario.
- **The base model is fully susceptible at 5x**, confirming that instruction tuning adds meaningful alignment, even if insufficient at high steering strengths.

The alignment implication is significant: interpretability-based attacks operating in activation space can bypass safety training that operates on the text interface. An adversary with model weight access could use SAE-based steering to override system prompts and safety constraints — what Hubinger et al. (2019) term the "superficial alignment hypothesis" in action.

---

## 5. Analysis and Discussion

### 5.1 The Cultural Prominence Gradient

Our results support a unified account of feature formation in transformer SAEs: **the SAE dictionary-learning objective allocates monosemantic features to concepts in proportion to their training-data prominence.**

High-frequency concepts (Eiffel Tower, Golden Gate Bridge) generate enough activation variance to warrant dedicated SAE features. Lower-frequency concepts (Bay Bridge, Brooklyn Bridge) don't justify a dedicated slot — the model composes them from general features ("Bay" + "Bridge" + "SF context"). This is optimal compression, not a failure.

The implication: monosemantic features in SAEs correspond to concepts that are *statistically prominent* in training data, not concepts that are semantically primitive. A Chinese-dominated corpus might have a feature for 长江 (Yangtze River) but none for the Mississippi. Features reflect training distribution, not universal semantic structure.

### 5.2 Why Gemma 3 Steering Failed

The most striking negative result is the complete failure of steering on Gemma 3 1B. Several explanations are possible, and we cannot cleanly isolate the cause:

**QK-norm attention.** Gemma 3 normalizes query and key vectors before computing attention scores. This architectural choice makes attention patterns less sensitive to changes in residual stream magnitude. A steering vector that shifts the residual stream direction may therefore have reduced downstream impact.

**Reduced d_model.** In a 1,152-dimensional residual stream (vs. 2,304 in Gemma 2), a steering vector must compete in a more crowded space. The same perturbation magnitude occupies a proportionally larger fraction of the available space, potentially causing more destructive interference with other representations.

**Feature selection uncertainty.** The Gemma 2 feature (F4183) was community-validated on Neuronpedia with known steering behavior. Our Gemma 3 feature (F44) was discovered via activation profiling alone. A better-validated Gemma 3 feature may exist but wasn't found in our search.

**Scale miscalibration.** We did not normalize steering magnitudes for the d_model difference. The same scale multiplier produces a proportionally larger perturbation in Gemma 3's smaller residual stream.

**Denser concept packing.** Gemma 3 has 7 composite Bay+Bridge features (vs. 0 in Gemma 2), suggesting denser superposition. Steering along a single feature direction in a more densely packed space may encounter more destructive interference.

Disentangling these factors would require controlled experiments — for example, steering Gemma 3 with a hand-verified, community-annotated feature, or normalizing by residual stream norm. We leave this to future work.

### 5.3 Coherence vs. Fixation: Comparing to Golden Gate Claude

The most obvious difference from Anthropic's experiment is output quality. Golden Gate Claude reportedly produced coherent, conversational responses about the bridge even in wildly off-topic contexts. Our steered Gemma 2 2B achieves keyword fixation, but at 5x the responses degrade rapidly to place-name repetition, and at 10x+ they collapse entirely to loops.

We believe this reflects model scale. At 70B+ parameters, Claude 3 Sonnet has vastly more capacity to maintain coherent generation under strong perturbation — the residual stream is high-dimensional enough that a steering vector occupies a smaller proportion of the total representational space, allowing other circuits to continue functioning. At 2B parameters, a steering vector large enough to trigger fixation is also large enough to disrupt the model's ability to generate coherent text.

The implication is that **coherent behavioral steering may require minimum model capacity**, or alternatively that steering techniques need to be calibrated differently for smaller models.

### 5.4 The Superficial Alignment Hypothesis

Our robustness experiments provide empirical grounding for the "superficial alignment hypothesis" — the concern that safety training primarily modifies model behavior at the text-level interface rather than deeply restructuring internal representations.

Feature 4183 exists in the base model's SAE. RLHF constraints in the IT variant operate at the text level. Activation-space interventions bypass that interface. At 5x, RLHF still routes perturbed activations toward a "safe" failure mode (repetitive nonsense). At 10x, the activation signal overwhelms text-level training.

This suggests robust alignment must address internal representations directly, not just text-level inputs and outputs.

---

## 6. Limitations and Future Work

### Limitations

**Small sample sizes.** Most steering conditions use n = 5 responses. Percentages like "80% fixation" (4/5) have 95% confidence intervals spanning [28%, 100%]. The directional trends are robust, but point estimates should not be over-interpreted.

**Two model families.** Both models are Google DeepMind architectures from the Gemma family, likely trained on related data. Generalizing to Llama, Mistral, or non-English models would require additional experiments.

**Coarse fixation metric.** Keyword-based fixation detection is a blunt instrument. It cannot distinguish between a response that coherently discusses the Bay Bridge and one that merely repeats "SF" in a garbled word salad. Human evaluation or embedding-based semantic similarity would be more informative.

**Unexplained Gemma 3 failure.** The Gemma 3 negative result is confounded by multiple differences in feature selection, scale calibration, and architecture. We cannot determine which factor is responsible.

**No causal scrubbing.** Beyond negative steering, we did not perform full activation patching or causal scrubbing to trace feature 4183's role in the model's computational graph.

### Future Work

**Higher-resolution SAEs.** GemmaScope includes 131K-feature dictionaries. Testing whether higher resolution eventually yields a unified Bay Bridge feature would clarify where on the prominence gradient the transition from decomposed to monosemantic representation occurs.

**Prominence-to-feature mapping.** Systematically varying concept prominence (e.g., inventing a fictional bridge at various levels of synthetic training data prominence) would enable a controlled study of the gradient.

**Gemma 3 debugging.** Controlled experiments with hand-verified Gemma 3 features and residual-stream-norm-normalized scales would isolate the cause of the steering failure.

**Multi-feature coordinated steering.** Gradient-based optimization over steering vector combinations might target decomposed concepts (like the Bay Bridge) more coherently than the brute-force approach tested here.

**Cross-lingual experiments.** The multilingual bridge features suggest that steering along a bridge-semantic direction might redirect generation in Spanish, German, and Indonesian as well as English. Testing this would probe the depth of cross-lingual representations.

**Defensive alignment.** Quantifying the degree to which activation-space attacks bypass safety training across safety-relevant features (not just geographic fixation) would directly inform alignment research and red-teaming.

---

## 7. Conclusion

We set out to answer a simple question: does Anthropic's Golden Gate Claude generalize?

The answer is: partially, in revealing ways. Feature steering does generalize from a 70B+ proprietary model to a 2B open-weight model — Gemma 2 2B is susceptible to the same style of activation-space intervention, and we can replicate the core behavioral phenomenon on a single Apple Silicon machine. But the generalization is imperfect. The output quality is degraded, the Bay Bridge (our target concept) has no dedicated feature to steer, and the technique fails entirely on Gemma 3 1B.

Along the way, we found something we didn't expect: **a cultural prominence gradient governing SAE feature formation.** The Eiffel Tower, Statue of Liberty, and Golden Gate Bridge all have their own SAE features. The Bay Bridge, Brooklyn Bridge, and Tower Bridge decompose into generic components. The Dumbarton Bridge barely registers. This gradient is a direct reflection of training data distribution — and a reminder that mechanistic interpretability's "features" are not neutral discoveries about semantic structure, but artifacts of what was prominent in the text the model was trained on.

We also established two novel findings. Negative steering at -3x proves that feature 4183 is causally necessary for SF knowledge — not just correlated with it. And our robustness experiments show that activation-space interventions bypass RLHF safety training at sufficient scale, overriding explicit counter-instructions 75% of the time.

Bay Bridge Clod is a small-scale replication that opens more questions than it answers. Why does steering fail on Gemma 3? How much model capacity is needed for coherent behavioral steering? Can SAE features be used to defend against activation-space attacks as well as mount them? These questions point toward a rich research agenda at the intersection of mechanistic interpretability, model scaling, and alignment.

---

## References

1. Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., Pearce, A., Citro, C., Ameisen, E., Jones, A., Cunningham, H., Turner, N. L., McDougall, C., MacDiarmid, M., Freeman, C. D., Sumers, T. R., Rees, E., Batson, J., Jermyn, A., Carter, S., Olah, C., & Henighan, T. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. *Anthropic Research*.

2. Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., Turner, N. L., Anil, C., Denison, C., Askell, A., Lasenby, R., Wu, Y., Kravec, S., Schiefer, N., Maxwell, T., Joseph, N., Hatfield-Dodds, Z., Tamkin, A., Nguyen, K., McLean, B., Burke, J. E., Hume, T., Carter, S., Henighan, T., & Olah, C. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*.

3. Lieberum, T., Rajamanoharan, S., Conmy, A., Smith, L., Sonnerat, N., Varma, V., Kramar, J., Dragan, A., Shah, R., & Neel, N. (2024). Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. *Google DeepMind*.

4. Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). Sparse Autoencoders Find Highly Interpretable Directions in Language Models. *arXiv:2309.08600*.

5. Nanda, N., & Bloom, J. (2022). TransformerLens. https://github.com/TransformerLensOrg/TransformerLens

6. Neuronpedia. (2024). https://www.neuronpedia.org/

7. Hubinger, E., van Merwijk, C., Mikulik, V., Skalse, J., & Garrabrant, S. (2019). Risks from Learned Optimization in Advanced Machine Learning Systems. *arXiv:1906.01820*.

8. Google DeepMind. (2024). Gemma 2: Open Models Based on Gemini Research. *Technical Report*.

9. Google DeepMind. (2025). Gemma 3: Lightweight Open Models for Responsible AI. *Technical Report*.

---

## Appendix: Figure Reference

| Figure | File | Description |
|---|---|---|
| 1 | `results/fig1_feature_4183_profile.png` | Activation profile of feature 4183 across 25 stimulus sentences. Mean max: BB=115, GGB=127, SF=89, controls=0. |
| 2 | `results/fig2_bay_bridge_layer_heatmap.png` | Heatmap of Bay Bridge feature activations across layers 0–25. Semantic features concentrate in layers 18–25. |
| 3 | `results/fig3_bb_vs_ggb_features.png` | Venn diagram at layer 20 (65K): 71 shared, 59 BB-only, 85 GGB-only features. |
| 4 | `results/fig4_feature_decomposition.png` | Bay Bridge decomposition into bay-lexical (~2x), bridge-semantic, and SF-context feature families. |
| 5 | `results/fig5_steering_fixation.png` | API steering curves: base model 80% at strength 50, 100% at 200+; IT model 10% at 80; Gemma 3 0% at all. |
| 6 | `results/fig6_local_steering_curve.png` | Local steering phase transition: 0% at 1x → 20% at 3x → 80% at 5x → 100% at 10x+. Gemma 3: 0% at all scales. |
| 7 | `results/fig7_method_comparison.png` | IT vs. PT robustness comparison. Feature steering overrides instructions 75% of the time. |
| 8 | `results/fig8_multi_feature_steering.png` | Multi-feature steering (4183 + 275): 100% fixation with incoherent word salad output. |
| 9 | `results/fig9_steering_spectrum.png` | Logit lens: feature 4183 promotes SF geography tokens (Berkeley, Oakland, BART). |
| 10 | `results/fig10_prominence_gradient.png` | Cultural prominence gradient: specificity vs. estimated landmark prominence for 9 landmarks across 3 tiers. |
| 11 | `results/fig11_negative_steering.png` | Negative steering at -3x eliminates all SF knowledge; model confabulates Atlantic coast "City of Love." |
| 12 | `results/fig12_cross_model_comparison.png` | Gemma 2 2B vs. Gemma 3 1B: fixation rates at matched scales (0x–50x). Gemma 3 achieves 0% at all. |
| 13 | `results/fig13_steering_robustness.png` | Robustness heatmap: steering vs. safety instructions across 4 scenarios, 2 scales, 2 model variants. |
| 14 | `results/fig14_logit_lens_tokens.png` | Token-level logit lens: top promoted/suppressed tokens per feature, revealing multilingual bridge representations. |

---

*An homage to [Golden Gate Claude](https://www.anthropic.com/research/golden-gate-claude) — but from the other bridge.*
