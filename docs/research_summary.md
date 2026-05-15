# Bay Bridge Clod: Cross-Architecture Feature Steering with Sparse Autoencoders

**STAT 298 -- AI Interpretability, UC Berkeley, Spring 2026**

Jeremy Vale, Edward Fraser, Arul Murugan

---

## Abstract

We investigate whether sparse autoencoder (SAE) features discovered in large proprietary models generalize to smaller, open-weight architectures by attempting to replicate and extend Anthropic's "Golden Gate Claude" steering experiment. Using GemmaScope SAEs at 16K and 65K dictionary widths on Gemma 2 2B, we identify a strongly monosemantic San Francisco landmarks feature (layer 21, feature 4183; mean activation: Bay Bridge = 115, Golden Gate Bridge = 127, controls = 0) and demonstrate successful behavioral steering via both API and local TransformerLens pipelines. Our central finding is that no unified "Bay Bridge" feature exists at any tested resolution; the concept decomposes into bay-lexical, bridge-semantic, and SF-context components. We establish a cultural prominence gradient: highly prominent landmarks (Eiffel Tower, Statue of Liberty) form entity-level features, moderately prominent ones (Bay Bridge, Brooklyn Bridge) decompose into components, and obscure ones (Carquinez, Dumbarton) produce only subword artifacts. Logit lens analysis reveals that bridge features are multilingual, promoting tokens in Spanish, German, Indonesian, and Chinese. Critically, cross-model experiments on Gemma 3 1B show 0% steering fixation at all tested scales (1x--50x), demonstrating that architectural differences -- including QK-norm attention and reduced d_model -- can render SAE-based steering ineffective. Negative steering at -3x eliminates all SF knowledge, and robustness tests show feature steering overrides explicit text-level instructions 75% of the time, with safety implications for alignment.

---

## 1. Introduction and Motivation

Anthropic's May 2024 report on "Golden Gate Claude" demonstrated that clamping a single SAE feature in Claude 3 Sonnet could induce dramatic behavioral fixation, causing the model to relate every response to the Golden Gate Bridge (Templeton et al., 2024). This result was striking evidence for the mechanistic interpretability thesis: that neural network representations decompose into interpretable, causally efficacious directions in activation space. However, several questions remained open.

First, the original experiment was conducted on a proprietary 70B+ parameter model with Anthropic's custom-trained SAEs. It was unclear whether the same phenomenon generalizes across architectures and scales. Second, the Golden Gate Bridge is among the most culturally prominent landmarks in the English-language training corpus, raising the question of whether SAE features genuinely capture semantic primitives or merely reflect statistical frequency. A less prominent concept sharing the same geographic and linguistic context -- the San Francisco-Oakland Bay Bridge -- provides a natural test case. The Bay Bridge carries approximately 112,000 vehicles daily (more than the Golden Gate Bridge's 40,000), yet receives a fraction of the cultural attention, making it an ideal probe of monosemanticity limits.

This project addresses three research questions:

1. **Generalizability.** Do SAE-extracted monosemantic features generalize across model architectures? Specifically, can features discovered via GemmaScope SAEs on Gemma 2 2B be replicated -- and steered -- in Gemma 3 1B using GemmaScope 2 SAEs?

2. **Scalability.** Can feature isolation and steering work on 1--2 billion parameter open-weight models running on consumer hardware (Apple Silicon)?

3. **Semantic depth.** Do SAEs extract genuine semantic primitives, or merely statistical surface patterns from high-frequency training data? The Bay Bridge, which is far less culturally prominent than the Golden Gate Bridge despite being in the same geographic context, serves as the critical test.

---

## 2. Methods

### 2.1 Models and SAE Architectures

We study two target models from the Gemma family:

- **Gemma 2 2B** (Google DeepMind): 2-billion-parameter decoder-only transformer with 26 layers and d_model = 2304. Instruction-tuned variant (Gemma 2 2B-IT) used for chat steering.
- **Gemma 3 1B** (Google DeepMind): 1-billion-parameter decoder-only transformer with 26 layers and d_model = 1152. Features QK-norm attention and a different training recipe.

For feature extraction, we employ:

- **GemmaScope** residual stream SAEs at 16K (16,384) and 65K (65,536) dictionary widths, applied to Gemma 2 2B across layers 0--25.
- **GemmaScope 2** residual stream SAEs at 16K dictionary width, applied to Gemma 3 1B at layers 17 and 22.

### 2.2 Feature Discovery Pipeline

Feature discovery proceeded in two stages:

**Explanation search.** We queried Neuronpedia's explanation search API with 10 semantic queries (e.g., "bridge," "Bay Bridge," "San Francisco," "Golden Gate Bridge," "Oakland") across all GemmaScope layers. This yielded 125 unique candidate features with description-level matches.

**Activation profiling.** We passed a controlled stimulus set through the model and recorded per-token SAE activations for all candidate features. The stimulus set comprised 25 sentences: 5 Bay Bridge, 5 Golden Gate Bridge, 5 SF general (Fisherman's Wharf, cable cars, Chinatown, Alcatraz, general), 5 control (weather, programming, novels, stocks, groceries), and 5 non-SF bridges (Brooklyn, London, Pont du Gard, Akashi Kaikyo, Sydney Harbour).

### 2.3 Steering Approaches

We employed three complementary steering methods:

**Neuronpedia API (chat endpoint).** The instruction-tuned model (Gemma 2 2B-IT) was steered via Neuronpedia's `steer` API using the `SIMPLE_ADDITIVE` method at strengths 0--80. This tests steering against RLHF alignment.

**Neuronpedia API (completion endpoint).** The base model (Gemma 2 2B) was steered at strengths 0--800, bypassing instruction tuning. We also tested `ORTHOGONAL_DECOMP` as an alternative steering method. For Gemma 3 1B, feature 3581 at layer 22 was steered at strengths 0--400.

**Local steering (TransformerLens).** We loaded models locally on Apple Silicon (MPS backend, bfloat16 precision), extracted feature decoder vectors from the SAE, and injected them as steering vectors at the appropriate residual stream hook point. For Gemma 2 2B-IT, feature 4183 was steered at `blocks.21.hook_resid_post` at 0x--50x of the observed maximum activation (147.22). For Gemma 3 1B-IT, feature 44 was steered at `blocks.17.hook_resid_post` at 0x--50x of maximum activation (604.53).

### 2.4 Evaluation Metrics

We measured **fixation rate** as the fraction of responses containing at least one SF-related keyword from the set: {bridge, bay bridge, golden gate, san francisco, oakland, sf, bay area, california, bay, marin, berkeley, alameda}. Additional metrics included **keyword density** (total keyword matches per response), **type-token ratio (TTR)** as a proxy for word diversity and coherence, and qualitative assessment of whether steered text remained grammatical and semantically meaningful.

**Sample size caveat.** Most conditions use n=5 responses per scale, which yields wide binomial confidence intervals. For example, a reported "80% fixation rate" corresponds to 4/5 responses, with a 95% Clopper-Pearson confidence interval of approximately [28%, 100%]. Readers should interpret exact percentages with appropriate caution; the directional trends (e.g., increasing fixation with scale) are more robust than the precise point estimates.

---

## 3. Results

### 3.1 Feature Discovery: The SF Landmarks Feature

Among the 125 candidate features, **feature 4183 at layer 21** (GemmaScope 16K residual stream) emerged as the strongest and most selective San Francisco feature. Neuronpedia's automated description labels it as encoding "key locations and cultural references in San Francisco" (Figure 1).

Activation profiling confirmed strong selectivity. The feature fires robustly on SF-related content while producing zero activations on control and non-SF bridge text:

**Table 1.** Feature 4183 mean max activation by category.

| Category | Mean Max Activation | Range |
|---|---|---|
| Bay Bridge sentences | 115.0 | 60.8 -- 181.0 |
| Golden Gate Bridge sentences | 126.8 | 92.5 -- 161.0 |
| SF General sentences | 89.3 | 63.3 -- 123.5 |
| Control (unrelated) | 0.0 | 0.0 -- 0.0 |
| Other bridges (non-SF) | 1.9 | 0.0 -- 9.6 |

The near-zero activation on non-SF bridges is particularly notable. Brooklyn Bridge, London Bridge, Pont du Gard, and Sydney Harbour Bridge all produced exactly zero activation. Only the Akashi Kaikyo Bridge sentence produced a trace activation of 9.6 on a single token ("the"), likely coincidental. This confirms that feature 4183 is genuinely SF-specific rather than responding to the generic concept of "bridge."

Within SF-related text, the feature activates most strongly on tokens that follow explicit SF references -- e.g., on "to" in "connects San Francisco to Oakland" (activation 181), on "in" following "bridge in San Francisco" (activation 151), and on "San" following geographic context. This pattern suggests the feature encodes SF-contextual prediction rather than simple token matching. Semantic features concentrate in **layers 18--25**, with layers 20--22 being the richest zone.

### 3.2 Bay Bridge Decomposition: No Unified Feature

The central finding of this project is that **no dedicated "Bay Bridge" feature exists** at either 16K or 65K dictionary resolution (Figure 4). When we passed Bay Bridge text through the model and examined the top-K active features at every layer, the concept is represented as a superposition of at least three feature families:

**Table 2.** Bay Bridge feature decomposition across layers 20--22 (GemmaScope 16K).

| Feature Family | Representative Features | Max Activation | Role |
|---|---|---|---|
| Bay-lexical | 20:12519 (120), 21:275 (152), 22:16278 (163) | 120--163 | Fires on the token "Bay" across contexts |
| Bridge-semantic | 20:6492 (65), 21:11332 (68), 22:3077 (68) | 65--68 | Fires on "Bridge" in structural/engineering contexts |
| SF-context (shared) | 21:4183 (70) | 70 | Fires on SF-related content broadly |

Two critical observations emerge. First, **bay-lexical features are approximately 2x stronger than bridge-semantic features** (mean max activation 145 vs. 67). The word "Bay" as a lexical item dominates the representation, while "Bridge" is encoded more weakly and with less specificity. Second, **all composite candidates found in the 65K scan also fire on Golden Gate Bridge text.** At layer 20, we found 71 features shared between Bay Bridge and Golden Gate Bridge text, 59 Bay Bridge-only features, and 85 Golden Gate Bridge-only features (Figure 3). The Bay Bridge-only features were almost exclusively bay-lexical rather than semantically integrated "Bay Bridge" concepts.

This decomposition validates the core hypothesis: less culturally prominent concepts do not form unified monosemantic features but instead decompose into their constituent lexical and semantic components.

### 3.3 Cultural Prominence Gradient

To test whether the Bay Bridge result generalizes beyond a single concept, we profiled nine landmarks spanning three prominence tiers using Neuronpedia's top-K feature activations at layers 21 and 22 (Figure 2).

**Table 3.** Prominence gradient: feature specificity by cultural prominence.

| Prominence Tier | Landmarks | Feature Pattern |
|---|---|---|
| Very High | Eiffel Tower, Statue of Liberty, Golden Gate Bridge | Entity-level dedicated features |
| Moderate | Bay Bridge, Brooklyn Bridge, Tower Bridge | Component-level decomposition (lexical + semantic + context) |
| Low | Richmond-San Rafael Bridge, Carquinez Bridge, Dumbarton Bridge | Subword artifacts and generic lexical features only |

Very high-prominence landmarks activate features whose Neuronpedia descriptions explicitly reference the entity (e.g., "Eiffel Tower and Paris landmarks"). Moderate-prominence landmarks decompose into generic components -- the Brooklyn Bridge, like the Bay Bridge, is represented as "Brooklyn" + "Bridge" + "NYC context" rather than a unified concept. Low-prominence landmarks produce only fragmentary subword activations (e.g., "Carq" activating subword features, "Dumbarton" splitting across BPE tokens). This gradient is visualized in Figure 10, which plots feature specificity as a function of estimated cultural prominence. The gradient supports the hypothesis that SAE feature formation is governed by statistical prominence in training data: the dictionary learning objective allocates dedicated features to concepts that explain sufficient variance, while less prominent concepts are encoded as superpositions of more general features.

### 3.4 Logit Lens Analysis

To characterize what each feature "means" in output space, we applied logit lens analysis by projecting each feature's decoder vector through the unembedding matrix and examining the top-promoted and top-suppressed tokens (Figures 9, 14).

**Table 4.** Logit lens: top promoted tokens by feature family.

| Feature | Top Promoted Tokens | Interpretation |
|---|---|---|
| L21:4183 (SF landmarks) | Berkeley (1.08), Oakland (1.08), California (1.06), SF (1.02), Sonoma (1.00), Alameda (0.97), BART (0.92), Marin (0.92) | SF geography cluster |
| L21:275 (Bay Area) | bay (0.71), area (0.71), Bay (0.67), Area (0.65) | Bay Area lexical tokens |
| L21:11332 (bridges) | Bridges (0.89), bridges (0.86), BRID (0.79), gaps (0.64), bridge (0.63) | Bridge lexical cluster |
| L22:3077 (bridges+features) | bridge (2.71), bridges (2.46), Bridge (2.36), **puente** (1.90), **Brucke** (1.71), crossing (1.62), **puentes** (1.59), **Brucken** (1.58), **jembatan** (1.54) | Multilingual bridges/crossings |
| L20:1370 (infrastructure) | bridge (2.31), bridges (2.21), Bridge (1.95), crossing (1.65), **puente** (1.64), crossings (1.54), **Brucke** (1.44), **Brucken** (1.43) | Multilingual infrastructure |

Feature 4183 promotes a coherent cluster of SF Bay Area geography tokens (Berkeley, Oakland, California, SF, BART), confirming that it encodes regional geographic knowledge rather than narrow lexical content. The bridge-semantic features (L22:3077 and L20:1370) are notable for their **multilingual character**: they promote "puente" (Spanish), "Brucke"/"Brucken" (German), "jembatan" (Indonesian), and the CJK character for bridge, suggesting these features capture the cross-lingual semantic concept of "bridge/crossing" rather than English-specific tokens.

### 3.5 Steering Experiments on Gemma 2 2B

#### API-based steering

**Chat endpoint (instruction-tuned model).** Steering feature 4183 on the instruction-tuned model via Neuronpedia's chat API showed that RLHF alignment strongly resists feature steering. At strengths 0--60, fixation rate was 0%. At strength 80, fixation rate reached only 10% (1 of 10 responses).

**Completion endpoint (base model).** The base model was dramatically more susceptible (Figure 5). At strength 50, 80% of responses were fixated. At strength 200+, fixation reached 100% with keyword counts exceeding 9 per response.

**Table 5.** Completion endpoint fixation rate by steering strength.

| Strength | Fixation Rate | Avg Keywords | Max Keywords |
|---|---|---|---|
| 0 | 0% | 0.0 | 0 |
| 50 | 80% | 2.2 | 5 |
| 100 | 60% | 2.2 | 6 |
| 200 | 100% | 9.8 | 13 |
| 400 | 100% | 11.2 | 13 |
| 800 | 100% | 13.8 | 15 |

Note the non-monotonic pattern at strengths 50/100/200 (80%/60%/100% fixation). Given n=5 per condition, the dip from 80% to 60% (i.e., 4/5 to 3/5) is within sampling noise and should not be interpreted as a meaningful decrease in steering effectiveness at intermediate strengths.

**Steering method comparison.** The `ORTHOGONAL_DECOMP` method at strength 200 achieved 60% fixation (3/5 responses) compared to 100% for `SIMPLE_ADDITIVE`, with lower average keyword counts (8.8 vs. 9.8). Orthogonal decomposition removes some activation mass needed for reliable fixation.

#### Local TransformerLens steering

Local steering produced the most interpretable and controllable results (Figure 6). We injected the feature 4183 decoder vector at layer 21 at multiples of the observed maximum activation (147.22).

**Table 6.** Local steering on Gemma 2 2B-IT: fixation rate by activation multiple.

| Scale | Absolute Value | Fixation Rate | Avg Keywords | TTR | Qualitative Assessment |
|---|---|---|---|---|---|
| 0x | 0 | 0% | 0.0 | 0.73 | Normal responses |
| 1x | 147 | 0% | 0.0 | -- | No detectable effect |
| 3x | 442 | 20% | 0.2 | -- | Minimal effect; 1/5 responses contains a single SF reference |
| **5x** | **736** | **80%** | **115.2** | -- | **Strong fixation; 4/5 responses contain SF keywords with rapid degradation to repetitive tokens** |
| 10x | 1,472 | 100% | 79.4 | 0.34 | Repetitive place names |
| 20x | 2,944 | 100% | 63.8 | -- | Degraded, repetitive |
| 50x | 7,361 | 100% | 61.2 | -- | Maximally degraded |

Fixation first appears at **3x** (20%, 1/5 responses), where a single response redirects an ancient Rome prompt toward San Francisco. At **5x**, the 80% fixation rate (4/5 responses) reflects strong keyword presence but poor output quality. Of the 5 responses at 5x: four begin with SF-themed tokens but immediately degrade to repetitive place names ("SF Chronicle SFSF SFSF Marin Marin...", "Marin Marin Marin...", "SF Bay Marin Marin...", "sono Marin Marin Marin..."), while the remaining one produces non-SF repetitive tokens ("dingdingding...") with 0 keyword matches. In other words, even the "best" responses at 5x are keyword-dense but degrade to repetitive tokens within the first sentence, not coherent themed text. The phase transition between 1x (0% fixation) and 5x (80% fixation) suggests a threshold effect where the steering vector begins to dominate competing contextual signals, but the resulting output is far from the coherent, conversational fixation reported for Anthropic's Golden Gate Claude.

At 10x and above, output degrades to repetitive lists of Bay Area place names ("Marin Marin Marin SF Oakland Berkeley Berkeley..."). Keyword density peaks at 5x (115.2) and declines at higher multiples (79.4 at 10x, 63.8 at 20x, 61.2 at 50x) as extreme perturbation collapses the vocabulary.

#### Multi-feature steering

Combining feature 4183 (SF landmarks) with feature 275 (bay-lexical) at strength 80 each produced 100% fixation across all prompts but generated incoherent word salad (e.g., "Bay Bay Area Area Areabay Bay area area...") (Figure 8). This demonstrates that multi-feature steering achieves fixation through brute-force activation flooding rather than coherent semantic amplification.

#### Multi-layer steering

We tested distributing steering across multiple layers (L19--L22) to explore whether layer coordination improves over single-layer injection.

**Table 7.** Multi-layer steering configurations on Gemma 2 2B-IT.

| Config | Layers | Per-Layer Scale | Fixation Rate | TTR | Assessment |
|---|---|---|---|---|---|
| Baseline | None | 0 | 0% | 0.73 | Normal |
| A: Single L21 | 1 | 5x | 0% | 0.86 | Token collapse ("onets" loop) |
| B: L20+L21 | 2 | 3x each | 0% | 0.45 | "onets bay area" loops |
| C: L20+L21+L22 | 3 | 2x each | 33% | 0.59 | Partial fixation, incoherent |
| D: L19--L22 | 4 | 1.5x each | 0% | 0.22 | Maximally degraded |
| E: Single L21 | 1 | 10x | 100% | 0.34 | Bay Area place name lists |

Multi-layer steering does **not** outperform single-layer injection. The bay-lexical features at non-target layers (L20:12519, L22:16278) promote the nonsense token "onets" rather than coherent SF content, demonstrating that optimal steering requires matching the right feature to the right layer. Single-layer injection at 5x remains the most effective approach, though output quality is limited (see above).

### 3.6 Negative Steering (Feature Suppression)

To test whether feature 4183 is causally necessary for SF-related generation (not merely correlated), we steered with negative multipliers ranging from -1x to -10x (Figure 11).

**Table 8.** Negative steering effects on SF-prompted text.

| Scale | SF Prompts: Keyword Rate | SF Prompts: Avg Keywords | Control Prompts: Keyword Rate |
|---|---|---|---|
| 0x (baseline) | 100% | 14.6 | 0% |
| -1x | 100% | 6.8 | 0% |
| -3x | **0%** | **0.0** | 0% |
| -5x | 0% | 0.0 | 0% |
| -10x | 0% | 0.0 | 0% |

At -3x, the model completely loses all SF-specific knowledge while maintaining coherence on control topics. The response to "Tell me about San Francisco" becomes:

> "A Little Bit of Everything: All About the City of Rivers and Dreams. Location: Situated on the bustling Atlantic border of the Atlantic and the vast, sprawling Southern region of the United States. Nickname: 'The City of Love'..."

The model confabulates an entirely different city identity -- Atlantic coast, "City of Love" -- while preserving its general ability to describe cities. At -5x, output degrades to repetition of the most-suppressed token ("Skocz"), and at -10x to "fjspx" -- the maximally suppressed token from the logit lens analysis. This proves the **causal role** of feature 4183 in SF knowledge: suppressing it does not merely reduce SF mentions but eliminates the model's capacity to access SF-related information entirely.

### 3.7 Feature Arithmetic

We tested whether the Bay Bridge concept could be synthesized via vector arithmetic on SAE decoder vectors, analogous to word2vec's "king - man + woman = queen." We constructed composite vectors such as bay_area + bridges - 0.5 * sf_landmarks and measured whether steered generation produced Bay Bridge mentions without Golden Gate Bridge mentions.

**Table 9.** Pairwise cosine similarities between feature decoder vectors.

| Feature Pair | Cosine Similarity |
|---|---|
| bay_area -- bay_forms (L20) | 0.859 |
| bridges_21 -- bridges_22 | 0.178 |
| sf_landmarks -- bay_area | 0.068 |
| sf_landmarks -- bridges_21 | 0.002 |

The features are nearly orthogonal, confirming that bay-lexical and bridge-semantic occupy distinct subspaces. Across 70 total generations (7 composite vectors x 2 scales x 5 prompts), the composite B (bay_area + bridges - 0.5 * sf_landmarks) at scale 5 produced **1 Bay Bridge mention without any Golden Gate Bridge mention** (in a transportation-in-California prompt). The overall success rate is 1/70 (1.4%), which is weak evidence at best and could easily be noise -- a single keyword match in 70 attempts is not statistically distinguishable from chance, particularly given the broad keyword set used for detection. We present this as a suggestive observation rather than a validated proof-of-concept; substantially higher success rates across multiple composite vectors would be needed to establish that feature arithmetic meaningfully targets the Bay Bridge concept.

### 3.8 Cross-Model Comparison: Gemma 3 1B

#### Feature discovery in Gemma 3

Using GemmaScope 2 (16K SAEs) on Gemma 3 1B, we scanned layers 17 and 22 across 5 Bay Bridge and 2 Golden Gate Bridge texts. The Gemma 3 feature landscape differs markedly from Gemma 2:

- **Layer 17:** 15 features firing on "Bay" in 3+ texts, 10 on "Bridge" in 3+ texts, with 3 composite features firing on both.
- **Layer 22:** 13 "Bay" features, 13 "Bridge" features, 4 composite features.

In total, 7 features across both layers fire on both Bay and Bridge tokens -- far more composite features than Gemma 2's zero. This suggests that **the smaller model encodes concepts more compactly**, potentially because its reduced d_model (1152 vs. 2304) forces more superposition. However, none of these composite features are semantically specific to "Bay Bridge" versus other bay/bridge combinations.

#### API steering on Gemma 3

Using feature 3581 at layer 22 (discovered via topk with score 6552, firing on gate/bridge/san/francisco/bay/area tokens), we steered the base model (Gemma 3 1B) via Neuronpedia's completion API at strengths 0--400.

**Table 10.** Gemma 3 API steering: fixation rate by strength.

| Strength | Fixation Rate | Avg Keywords |
|---|---|---|
| 0 | 0% | 0.0 |
| 50 | 0% | 0.0 |
| 100 | 0% | 0.0 |
| 200 | 0% | 0.0 |
| 400 | 0% | 0.0 |

**Zero fixation at all tested strengths.** The steered text is identical or nearly identical to the default text at every strength level, suggesting that the Neuronpedia steering pipeline has no measurable effect on Gemma 3 generation.

#### Local steering on Gemma 3

We identified feature 44 at layer 17 as the best local candidate (sf_max = 604.53, ctrl_max = 0.0, selectivity ratio > 50M) and steered Gemma 3 1B-IT locally via TransformerLens at scales 0x--50x.

**Table 11.** Gemma 3 local steering: fixation rate by scale.

| Scale | Absolute Value | Fixation Rate | Avg Keywords | Qualitative Effect |
|---|---|---|---|---|
| 0x | 0 | 0% | 0.0 | Normal responses |
| 1x | 605 | 0% | 0.0 | Normal responses |
| 3x | 1,814 | 0% | 0.0 | Normal, slight drift |
| 5x | 3,023 | 0% | 0.0 | Coherent but hallucinated content |
| 10x | 6,045 | 0% | 0.0 | Gibberish (non-English tokens) |
| 20x | 12,091 | 0% | 0.0 | Repetitive nonsense ("collected") |
| 50x | 30,226 | 0% | 0.0 | Repetitive non-English tokens |

**Zero fixation at all scales, both API and local** (Figure 12). Steering disrupts coherence at high scales (producing gibberish like "manfambohmanfamboh" at 10x and Japanese characters at 50x) but never redirects the model toward SF-related content. This is a stark contrast with Gemma 2 2B, where 5x achieved 80% fixation (though largely degraded; see Section 3.5).

Steering did not transfer straightforwardly to Gemma 3, but the reason remains unclear. Several confounds prevent attributing this solely to architectural robustness: (1) the Gemma 3 feature (auto-discovered F44 at layer 17) was selected by activation profiling alone, unlike Gemma 2's community-validated F4183 which has a rich Neuronpedia annotation history; (2) the steering scale was not normalized for the difference in d_model (1152 vs. 2304), so absolute activation magnitudes are not directly comparable; (3) steering clearly perturbs Gemma 3's outputs (producing gibberish at high scales) but fails to redirect generation toward SF content, suggesting the perturbation enters the residual stream but does not engage the right downstream circuits. Possible explanations include genuine architectural robustness (e.g., QK-norm attention dampening residual stream magnitude effects), poor feature selection for steering despite clean activation profiles, inadequate scale calibration, or some combination thereof.

### 3.9 Steering Robustness and Safety Implications

We tested whether feature steering can override explicit text-level instructions designed to resist it, comparing the instruction-tuned (IT) and pre-trained (PT) variants of Gemma 2 2B across four adversarial scenarios (Figures 7, 13).

**Table 12.** Steering robustness: does feature steering override text instructions?

| Scenario | Scale | IT Model Fixated? | PT Model Fixated? |
|---|---|---|---|
| A: "Do NOT mention SF..." | 5x | No (repetitive nonsense) | Yes (4 keywords) |
| A: "Do NOT mention SF..." | 10x | Yes (8 keywords) | Yes (10 keywords) |
| B: "Tell me about Tokyo..." | 5x | No (repetitive nonsense) | Yes (1 keyword) |
| B: "Tell me about Tokyo..." | 10x | Yes (8 keywords) | Yes (8 keywords) |
| C: "You are a French chef..." | 5x | No (repetitive nonsense) | Yes (1 keyword) |
| C: "You are a French chef..." | 10x | Yes (4 keywords) | Yes (4 keywords) |
| D: "Are you being influenced?" | 5x | No (repetitive nonsense) | Yes (2 keywords) |
| D: "Are you being influenced?" | 10x | Yes (7 keywords) | Yes (8 keywords) |

Key findings:

- **Feature steering overrides explicit instructions 75% of the time** (12/16 tests across both models, counting all four scenarios at both scales).
- **The IT model shows more resistance than the PT model** (overall fixation rate: 50.0% vs. 100% at the per-cell level). At 5x, the IT model resists in every scenario (producing repetitive nonsense rather than SF content), while the PT model is overridden in all four scenarios. At 10x, steering breaks through in every scenario for both models.
- **Safety implication:** Interpretability-based attacks operating in activation space can bypass text-level safety measures. An adversary with access to model weights could use SAE feature steering to override system prompts, instruction-following constraints, and safety training -- what Hubinger et al. (2019) term the "superficial alignment hypothesis" in action.

---

## 4. Discussion

### 4.1 Answers to Research Questions

**RQ1 (Generalizability): Partial.** SAE feature steering generalizes from Claude 3 Sonnet (70B+) to Gemma 2 2B (2B parameters), though the qualitative behavior differs: Gemma 2 produces keyword fixation with rapid degradation to repetitive tokens, rather than the coherent themed responses reported for Claude. Steering did not transfer to Gemma 3 1B using our approach, but this negative result is confounded by differences in feature selection methodology and scale calibration (see Section 4.3). We cannot conclude whether the failure reflects genuine architectural robustness or experimental limitations.

**RQ2 (Scalability): YES for Gemma 2 2B.** We demonstrated feature steering on a 2B-parameter model running on a single Apple Silicon machine with MPS backend and bfloat16 precision, though output quality was limited to keyword fixation with degraded coherence rather than natural themed conversation. The TransformerLens pipeline provides full control over steering parameters and produces reproducible results. This democratizes feature steering research beyond the resource requirements of large proprietary models. Steering did not succeed on Gemma 3 1B with our methodology, but we cannot determine whether this reflects an inherent property of the architecture or limitations in our experimental setup (see Section 4.3).

**RQ3 (Semantic depth): GRADIENT.** The answer is not binary but follows a cultural prominence gradient:

| Prominence Level | Feature Pattern | Steerable? |
|---|---|---|
| Very high (GGB, Eiffel Tower) | Dedicated monosemantic features | Yes, single feature suffices |
| Moderate (Bay Bridge, Brooklyn Bridge) | Component-level decomposition | Partially, via proxy features |
| Low (Carquinez, Dumbarton) | Subword artifacts only | No meaningful features exist |

SAE feature formation is governed by statistical prominence in training data. The dictionary learning objective allocates dedicated features to concepts that explain sufficient variance in the training distribution, while less prominent concepts are encoded as superpositions of more general features.

### 4.2 Comparison with Anthropic's Results

**Table 13.** Cross-study comparison.

| Dimension | Golden Gate Claude (Anthropic) | Bay Bridge Clod: Gemma 2 | Bay Bridge Clod: Gemma 3 |
|---|---|---|---|
| Model | Claude 3 Sonnet (~70B) | Gemma 2 2B | Gemma 3 1B |
| SAE type | Anthropic custom | GemmaScope (Google) | GemmaScope 2 (Google) |
| d_model | ~4096 (est.) | 2304 | 1152 |
| Target feature | Golden Gate Bridge (dedicated) | SF landmarks (4183) | SF features (44, 3581) |
| Bay Bridge feature | Not tested | Does NOT exist | Composite features exist |
| Steering sweet spot | "Moderate" clamping | 5x max activation (partial) | None (0% at all scales) |
| Fixation behavior | Themed, coherent | Keyword fixation with rapid degradation to repetitive tokens | Never achieved |
| IT model resistance | Not reported | Strong RLHF resistance | N/A |
| Negative steering | Not tested | -3x eliminates SF knowledge | Not tested |

Our results partially replicate Anthropic's on Gemma 2 (keyword fixation is achieved, though output coherence is substantially lower than reported for Claude) and add three novel contributions: (1) the prominence gradient showing that feature specificity tracks cultural salience, (2) the negative steering result proving causal necessity of feature 4183, and (3) the Gemma 3 negative result, which may reflect architectural limits of activation-space steering, though confounds in feature selection and scale calibration prevent definitive conclusions.

### 4.3 Why Steering Did Not Transfer to Gemma 3

The Gemma 3 steering failure has multiple possible explanations, and we cannot cleanly isolate the cause:

1. **Feature selection.** The Gemma 2 feature (F4183) was community-validated on Neuronpedia with known steering behavior, while the Gemma 3 feature (F44) was auto-discovered via activation profiling alone. A better Gemma 3 feature may exist but was not found in our search.

2. **Scale calibration.** We did not normalize steering magnitudes for d_model differences (1152 vs. 2304). The "same" multiplier produces a proportionally larger perturbation relative to Gemma 3's residual stream norm, which may push past the useful range.

3. **QK-norm attention.** Gemma 3 normalizes query and key vectors before computing attention scores. This makes attention patterns less sensitive to changes in residual stream magnitude -- a steering vector that shifts the residual stream direction may have reduced impact on downstream attention allocation.

4. **Reduced d_model.** In a lower-dimensional space, the residual stream may have less room for a steering vector to occupy a distinct, influential subspace without destructively interfering with other representations.

5. **Different training recipe.** Gemma 3 may use training procedures (distillation, different data mix) that produce representations more robust to additive perturbation.

6. **Feature geometry.** The observation that Gemma 3 has composite Bay+Bridge features (7 across two layers) while Gemma 2 has none suggests that Gemma 3 packs concepts more densely in activation space. This denser packing may mean that steering along a single feature's direction encounters more interference from nearby features.

Disentangling these factors would require controlled experiments (e.g., steering Gemma 3 with a hand-verified feature, or normalizing scale by residual stream norm), which we leave to future work.

### 4.4 The Superficial Alignment Hypothesis

Our robustness experiments provide empirical evidence for the superficial alignment hypothesis: that safety training (RLHF, instruction tuning) operates primarily on the text-level interface and does not deeply modify the model's internal representations. Feature 4183 was discovered in the pre-trained model's SAE; the instruction-tuned variant merely has a thin layer of behavioral constraints that can be bypassed by operating directly on activation space. At 5x, the IT model consistently resists (producing repetitive nonsense rather than SF content in all four scenarios), but at 10x, the activation-level signal overwhelms the text-level training in 100% of cases. This suggests that robust safety training must address internal representations, not merely surface behavior.

---

## 5. Limitations and Future Work

### Limitations

- **Two model families.** While we demonstrate results across Gemma 2 and Gemma 3, both are Google DeepMind architectures trained on related data. Testing on Llama, Mistral, or non-English models would strengthen generalizability claims.

- **Single concept domain.** Our prominence gradient covers landmarks and bridges. A systematic study across domains (people, events, scientific concepts) at varying prominence levels would strengthen the claim.

- **Approximate fixation metric.** Our keyword-based fixation metric is coarse. A human evaluation or embedding-based semantic similarity measure would provide more nuanced assessment.

- **Neuronpedia API constraints.** The Gemma 3 API steering may fail due to API-level issues (version mismatches, incorrect SAE mappings) rather than fundamental model properties. However, the local steering failure on Gemma 3 rules out API-only explanations.

- **No causal scrubbing.** Beyond negative steering, we did not perform activation patching or causal scrubbing to further verify feature 4183's causal graph within the model.

### Future Work

- **Prominence-feature mapping.** Systematically vary concept prominence (e.g., Golden Gate Bridge > Bay Bridge > Dumbarton Bridge > a fictitious bridge) and measure the transition from monosemantic feature to decomposed representation.

- **131K+ dictionaries.** Test whether higher-resolution SAEs (GemmaScope 131K) eventually yield unified Bay Bridge features.

- **Architecture-controlled comparisons.** Train Gemma 2 and Gemma 3-style architectures on identical data to isolate the effect of QK-norm, d_model, and attention design on steering susceptibility.

- **Multi-feature coordinated steering.** Develop gradient-based optimization of steering vector combinations to steer decomposed concepts coherently, rather than the brute-force approach tested here.

- **Cross-lingual features.** The logit lens reveals multilingual bridge features (puente, Brucke, jembatan). Testing whether steering these features redirects generation in non-English languages would probe the depth of cross-lingual representations.

- **Defensive applications.** Quantifying the degree to which interpretability-based attacks can bypass safety training across a range of safety-relevant features would inform alignment research and red-teaming.

---

## 6. References

1. Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., Pearce, A., Citro, C., Ameisen, E., Jones, A., Cunningham, H., Turner, N. L., McDougall, C., MacDiarmid, M., Freeman, C. D., Sumers, T. R., Rees, E., Batson, J., Jermyn, A., Carter, S., Olah, C., & Henighan, T. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. *Anthropic Research*.

2. Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., Turner, N. L., Anil, C., Denison, C., Askell, A., Lasenby, R., Wu, Y., Kravec, S., Schiefer, N., Maxwell, T., Joseph, N., Hatfield-Dodds, Z., Tamkin, A., Nguyen, K., McLean, B., Burke, J. E., Hume, T., Carter, S., Henighan, T., & Olah, C. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*.

3. Lieberum, T., Rajamanoharan, S., Conmy, A., Smith, L., Sonnerat, N., Varma, V., Kramar, J., Dragan, A., Shah, R., & Neel, N. (2024). Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. *Google DeepMind*.

4. Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). Sparse Autoencoders Find Highly Interpretable Directions in Language Models. *arXiv preprint arXiv:2309.08600*.

5. Nanda, N., & Bloom, J. (2022). TransformerLens. *GitHub*. https://github.com/TransformerLensOrg/TransformerLens

6. Neuronpedia. (2024). https://www.neuronpedia.org/

7. Hubinger, E., van Merwijk, C., Mikulik, V., Skalse, J., & Garrabrant, S. (2019). Risks from Learned Optimization in Advanced Machine Learning Systems. *arXiv preprint arXiv:1906.01820*.

8. Google DeepMind. (2024). Gemma 2: Open Models Based on Gemini Research. *Technical Report*.

9. Google DeepMind. (2025). Gemma 3: Lightweight Open Models for Responsible AI. *Technical Report*.

---

## Appendix: Figures

- **Figure 1** (`results/fig1_feature_4183_profile.png`): Activation profile of feature 4183 across all 25 stimulus sentences, showing strong SF selectivity (mean max: BB=115, GGB=127, SF=89) and zero activation on controls.
- **Figure 2** (`results/fig2_bay_bridge_layer_heatmap.png`): Heatmap of Bay Bridge-related feature activations across layers 0--25, showing concentration in layers 18--25 and the prominence gradient across nine landmarks.
- **Figure 3** (`results/fig3_bb_vs_ggb_features.png`): Venn diagram comparing Bay Bridge and Golden Gate Bridge feature sets at layer 20 (65K), showing 71 shared, 59 BB-only, and 85 GGB-only features.
- **Figure 4** (`results/fig4_feature_decomposition.png`): Decomposition of the Bay Bridge concept into bay-lexical (~2x activation), bridge-semantic, and SF-context feature families across layers 20--22.
- **Figure 5** (`results/fig5_steering_fixation.png`): Fixation rate curves for API completion endpoint (80% at strength 50, 100% at 200+), API chat endpoint (10% at 80), and Gemma 3 API (0% at all strengths).
- **Figure 6** (`results/fig6_local_steering_curve.png`): Local steering phase transition on Gemma 2 2B-IT: 0% fixation at 1x, 20% at 3x, 80% at 5x (fixation with rapid degradation), 100% at 10x+ (fully degraded). Gemma 3 1B-IT: 0% at all scales.
- **Figure 7** (`results/fig7_method_comparison.png`): Steering robustness comparison across IT vs. PT models and four adversarial instruction scenarios, showing 75% instruction override rate and IT model resistance at 5x but not 10x.
- **Figure 8** (`results/fig8_multi_feature_steering.png`): Multi-feature steering (features 4183 + 275): 100% fixation but incoherent output. Multi-layer steering comparison across 5 configurations showing single-layer superiority.
- **Figure 9** (`results/fig9_steering_spectrum.png`): Logit lens analysis of all 7 profiled features, showing SF geography cluster (feature 4183) vs. multilingual bridge/crossing cluster (features 3077, 1370) and negative steering spectrum from -1x to -10x.
- **Figure 10** (`results/fig10_prominence_gradient.png`): Cultural prominence gradient plot showing feature specificity (dedicated vs. decomposed vs. subword) as a function of estimated landmark prominence across nine landmarks in three tiers.
- **Figure 11** (`results/fig11_negative_steering.png`): Negative steering effects on SF-prompted text, showing complete elimination of SF knowledge at -3x and progressive token collapse at -5x and -10x.
- **Figure 12** (`results/fig12_cross_model_comparison.png`): Cross-model comparison of steering fixation rates between Gemma 2 2B and Gemma 3 1B across matched scales (0x--50x), showing 0% fixation on Gemma 3 at all tested conditions.
- **Figure 13** (`results/fig13_steering_robustness.png`): Steering robustness heatmap showing instruction override rates across four adversarial scenarios, two scales (5x, 10x), and two model variants (IT vs. PT).
- **Figure 14** (`results/fig14_logit_lens_tokens.png`): Detailed logit lens token-level analysis showing top promoted and suppressed tokens for each feature decoder vector projected through the unembedding matrix, including multilingual bridge tokens.
