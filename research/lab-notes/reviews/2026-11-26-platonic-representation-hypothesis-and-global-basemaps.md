# The Platonic Representation Hypothesis (2024–2026) and What It Means for Global Latent Basemaps

**Literature review and research synthesis — November 26, 2026**

This review synthesizes the state of the art on the **Platonic Representation Hypothesis (PRH)** through November 2026 — spanning Huh et al.'s original conjecture (`0232`), unsupervised embedding translation (`vec2vec`, `0315`), the 2026 wave of statistical and scale critiques (`0173`, `0316`, `0317`), formal proofs via linear structure, hierarchical grammars, and JEPAs (`0318`, `0319`, `0314`), and Hazy Research's functional cross-LLM rotation result (*Plato's Key*, `0313`, November 25, 2026). It then translates these results into concrete cartographic implications for **`latent-basemap`**, **`latent-sae`**, and **`latent-taxonomy`**, and defines five bounded, high-leverage experiment proposals ready to run on **GSV** (RTX 5090 32 GB, 123 GB RAM) using multi-encoder corpora already on disk.

> **Scope note:** This document is a literature synthesis and research design proposal. No new GPU jobs or basemap promotions are admitted by this review; published paper metrics are kept strictly distinct from our local GSV measurements. For the peer-reviewed execution protocol (revised after [`review-plato-campaign-20261126.md`](../../guides/review-plato-campaign-20261126.md) to a ~6 GPU-hour core campaign with `P4` removed and `P5` gated behind `P5-pre`), see [plan-plato-campaign-20261126.md](../../guides/plan-plato-campaign-20261126.md).

---

## 1. Executive Summary: Where the Platonic Representation Hypothesis Stands in Late 2026

Between May 2024 and November 2026, the Platonic Representation Hypothesis evolved from a bold empirical observation into a sharp, mathematically constrained theory with clear boundaries between **what genuinely converges across models** and **what does not**:

1. **Passive global geometric similarity was overstated — but relational topology converges at both local and global scales.** Gröger et al. (`0173`, ICML 2026) showed that uncalibrated global spectral metrics (CKA, CCA, Procrustes) are systematically inflated by model width ($d/n$) and depth (max-over-layer-pairs selection). Yet You et al. (`0317`, Sep 2026) proved that after identical permutation null-calibration, **relational structure converges robustly at BOTH local (`mKNN`) AND global ($H_0$ spanning skeleton) scales**, while **exact metric distances** fail to converge at either scale.
2. **Cross-modal fine-grained alignment collapses at million-point density.** Koepke et al. (`0316`, *Back into Plato's Cave*, Apr 2026) showed that cross-modal `mKNN` ($k=10$) falls **16×** when scaling from WIT-1K (**13.5%**) to LAION-15M (**0.8%**). At dense scale, vision and language inhabit distinct fine-grained *Umwelten* (perceptual worlds), agreeing primarily on **coarse semantic continents** rather than $k=15$ instance neighborhoods.
3. **Within-modality functional interchangeability is shockingly simple — and low-dimensional (~256 dims).** Hazy Research's *Plato's Key* (`0313`, Nov 25, 2026) moved beyond passive similarity to direct causal intervention across **12 base LLMs (8 families, 1.5B–27B)**: a closed-form **orthogonal Procrustes rotation + one global Frobenius scale** transfers factual keys at **41% median accuracy** (vs. **55%** self-swap; **73%** retention, cross-family **75%** $\ge$ within-family **69%**), chains across models ($A \to B \to C$) at **99%** retention, unlocks **18%** of recipient "dark memories," and retains **74% of full-width accuracy using just 256 principal components** per LLM.
4. **Why it happens — and why standard LLMs are inefficient at it.** Three complementary 2026 theories converge on the mechanism:
   - **Linear object–attribute signal + frequency noise** (Bangachev, Bresler, Polyanskiy, `0318`): cross-model signal rides on linear attribute structure (sparse SAE codes align *better* cross-modally than dense vectors), obscured by removable centering/scaling bias and finite-sample tail noise.
   - **Hierarchical inference peaks in middle layers** (Doshi et al., `0319`): Bayes-optimal belief propagation over shared abstract structure peaks in middle layers (matching Plato's Key's **22–38% depth** peak), while early layers reflect surface syntax (where naive `mKNN` peaks at **5% depth**!).
   - **Good views vs. bad views in JEPAs** (Balestriero & LeCun, `0314`, Oct 2026): proved as a formal theorem that JEPAs trained on distinct observations of the same scene (*good views*) converge to the **exact same representation up to one orthogonal rotation**, whereas next-token prediction is mathematically a *bad-view* JEPA requiring **42× more samples** — explaining why a **109M text JEPA** aligns better with DINOv2/CLIP than **72B LLMs**.

**The headline takeaway for `latent-basemap`:** A naive "one single 2D map where every model and modality interleaves at fine resolution" contradicts both *Back into Plato's Cave* (`0316`) and our own MONET modality-gap / draw-universality results. However, **four far more powerful cartographic capabilities** are directly supported by the 2026 evidence:
1. **Closed-form model docking** into a frozen basemap via a **256-d orthogonal Procrustes + Frobenius-scale substrate** (with local surgery handling only the high-residual *Umwelt* pockets);
2. **Macro-Atlas + Umwelt Zoom** — a shared, model-agnostic coarse continent frame (~150–2,000 rooms aligned on converging $H_0$ / coarse topology) paired with switchable per-encoder local lenses inside rooms;
3. **Differential Platonic Cartography** — mapping *where* encoders agree vs. diverge across concept frequency and density, bridged by sparse SAE concept subspaces (`latent-sae` $\times$ `latent-taxonomy`);
4. **Non-islanding multimodal & internal-LLM basemaps** — testing whether a single rotated **good-view text JEPA** eliminates the contrastive modality gap (`0231`), and mapping **256-d mid-layer LLM factual keys and dark-memory drift vectors**.

---

## 2. The Five-Act Literature Map (2022–November 2026)

| Act | Paper & `latent-labs` note | Core Claim / Method | Key Quantitative Finding | Relevance to Basemaps |
|---|---|---|---|---|
| **1. Precursors & Conjecture** | Moschella et al. (ICLR 2023) · [`0320`](../markdowns/0320-relative-representations-latent-communication.md) | Relative representations (cosine to shared anchors) yield zero-shot stitching invariant to $O(d)$ + scale. | Near-native zero-shot stitching across seeds, architectures, and languages. | Blueprint for anchor-relative universal basemap front-ends; connects to `micro_source10`. |
| **1. Precursors & Conjecture** | Huh, Cheung, Wang, Isola (ICML 2024) · [`0232`](../markdowns/0232-platonic-representation-hypothesis.md) | **PRH:** scaling models across architectures & modalities converge toward the PMI kernel of reality. | Cross-modal `mKNN` rises with vision & LLM capability on WIT-1K. | Explains why cross-modal retrieval works despite the modality gap (`0231`). |
| **1. Precursors & Conjecture** | Fumero et al. (NeurIPS 2024) + Sarkar (2026) · [`0321`](../markdowns/0321-latent-functional-maps.md) | **Latent Functional Maps:** align graph Laplacian eigenbases via small $k \times k$ operator $C$. | DINOv2 $\leftrightarrow$ MiniLM share spectral complexity (dist 0.043) but $C$ has $<0.05$ diagonal dominance; loses to Procrustes/relative reps. | Multi-scale diagnostic of coarse vs. fine manifold compatibility; negative control against spectral-only docking. |
| **1. Precursors & Conjecture** | Lan et al. (2024) · [`0322`](../markdowns/0322-sae-feature-space-universality.md) | **SAE Feature Universality:** compare LLMs in unfolded SAE feature space via SVCCA/RSA. | Strongest geometric universality in middle layers and coherent semantic subspaces. | Supports subspace-level cross-model `latent-taxonomy` bridging (paired with `0176`). |
| **2. Strong PRH & Subspaces** | Jha, Zhang, Shmatikov, Morris (NeurIPS 2025) · [`0315`](../markdowns/0315-vec2vec-universal-geometry-embeddings.md) | **`vec2vec` (Strong PRH):** unsupervised translation across text encoders via shared latent space + VSP loss. | Up to **0.92 cosine** & **100% Top-1** across BERT/T5/RoBERTa without paired data; breaks vector-DB privacy. | Enables unpaired docking of legacy/opaque embeddings; underscores embedding privacy risk. |
| **2. Strong PRH & Subspaces** | Kaushik et al. (Dec 2025, arXiv:2512.05117) | **Universal Weight Subspace Hypothesis:** spectral analysis of 1,100+ trained networks & LoRAs. | Independently trained models converge to shared low-rank spectral weight subspaces. | Complements activation-space universality (`0313`); hints at universal basemap-head subspaces. |
| **3. Rigorous Skepticism (2026)** | Gröger, Wen, Brbić (ICML 2026) · [`0173`](../markdowns/0173-platonic-aristotelian-view.md) | **Aristotelian View:** permutation null-calibration removes width ($d/n$) and depth ($\sqrt{\log M}$) confounders. | Calibrated global CKA convergence vanishes; local `mKNN` survives (neighbors yes, distances no). | Makes permutation null-calibration mandatory for any cross-model alignment claim. |
| **3. Rigorous Skepticism (2026)** | Koepke, Zverev, Ginosar, Efros (Apr 2026) · [`0316`](../markdowns/0316-back-into-platos-cave.md) | **Back into Plato's Cave:** stress-tests cross-modal `mKNN` at 15M scale & many-to-many captions. | `mKNN`@10 drops **16×** from **13.5%** (WIT-1K) to **0.8%** (LAION-15M); only coarse overlap survives (*Umwelten*). | Explains why fine cross-modal basemaps island/diverge at scale; motivates Macro-Atlas + Umwelt Zoom. |
| **3. Rigorous Skepticism (2026)** | You, Jang, Mo, Jung (Sep 2026) · [`0317`](../markdowns/0317-prh-structure-over-geometry.md) | **Structure over Geometry:** $2 \times 2$ disentanglement (local/global $\times$ relational/metric) via **$H_0$ skeleton overlap**. | Both local `mKNN` AND global $H_0$ skeleton converge after calibration; exact metric distances do not. | Validates separating a converging macro-skeleton from local non-metric placement. |
| **4. Formal Theory & Proofs** | Bangachev, Bresler, Polyanskiy (May 2026) · [`0318`](../markdowns/0318-representation-alignment-linear-structure.md) | **Signal / Bias / Noise:** links LRH $\to$ PRH; centering removes bias; data frequency drives noise. | SAE-extracted sparse linear features align **better** cross-modally than dense; alignment tracks word frequency. | Predicts spatially non-uniform Platonic agreement (core vs. tail) and SAE-enhanced cross-model docking. |
| **4. Formal Theory & Proofs** | Li et al. (Aug 2026, arXiv:2608.23720) | **PRH on World Models:** Predictive Consistency Assumption across DINO-WM encoders (DINOv2/SigLIP/MAE). | Shared state-transition prediction yields stitchable latent geometries for planning. | Extends functional convergence beyond static embeddings to dynamics/trajectory spaces. |
| **4. Formal Theory & Proofs** | Doshi et al. (Oct 2026) · [`0319`](../markdowns/0319-theory-platonic-representations-lms.md) | **Hierarchical PCFG + Belief Propagation:** explains middle-layer peak & similarity vs. coordinate alignment. | Code-switching converts neighborhood *similarity* to coordinate *alignment*; subtracting layer-$\ell{-}1$ linear prediction boosts alignment. | Directly testable on our 20-language FineWeb2 Jina embeddings and LLM layer-trajectory maps. |
| **4. Formal Theory & Proofs** | Balestriero & LeCun (Oct 2026) · [`0314`](../markdowns/0314-proving-improving-prh-jepa.md) | **Platonic Representation Theorem (JEPAs):** good views $\Rightarrow$ identical representations up to $R \in O(d)$. | **42×** fewer samples than next-token prediction; **109M** text JEPA beats **72B** LLMs; 1 rotation $\to$ **0.838 CIDEr** COCO. | Suggests a small good-view text JEPA + 1 rotation could unify image+text basemaps without the InfoNCE gap. |
| **5. Functional Breakthrough** | Cheng, Liu, Yau, Ré — Hazy Research (Nov 25, 2026) · [`0313`](../markdowns/0313-platos-key-hazy-research.md) | **Plato's Key:** closed-form Procrustes rotation + Frobenius scale swaps factual keys across 12 LLMs. | **41%** transfer vs **55%** self-swap (**73%** ret.); **99%** chaining; **256 PCs $\to$ 74%**; **18%** dark memories unlocked; `mKNN` layer pick gets only **4.5%**. | Proves low-rank orthogonal gauge invariance operationally; motivates 256-d canonical docking & dark-memory mapping. |

*(Companion `latent-labs` context: [`0231`](../markdowns/0231-modality-gap.md) Modality Gap, [`0176`](../markdowns/0176-sae-unstable-features-reproducible-subspaces.md) Unstable SAE Features / Reproducible Subspaces, [`0308`](../markdowns/0308-linear-probe-vs-linear-representation.md) Linear Probe vs. Linear World Model, [`0222`](../markdowns/0222-aligned-umap.md) AlignedUMAP.)*

---

## 3. Deep Dive: Hazy Research's *Plato's Key* and the 256-Dimension Result

Because Hazy Research's *Plato's Key* (`0313`, November 25, 2026) is the sharpest functional test of the PRH to date — and directly informs dimensionality and coordinate-docking design for `latent-basemap` — its mechanics deserve close inspection.

### 3.1 What they actually fit (and why simpler beat more flexible)

Given $< 5{,}000$ shared factual prompts (subject + relation, e.g., `"The capital of France is"`) recalled by both donor LLM $A$ and recipient LLM $B$, let $\tilde{Z}_A \in \mathbb{R}^{d_A \times n}$ and $\tilde{Z}_B \in \mathbb{R}^{d_B \times n}$ be centered hidden-state matrices at the last subject token (`"France"`). They fit a **zero-gradient-descent** map:

$$\hat{z}_B = \mu_B + s R (z_A - \mu_A), \qquad R = U V^\top \text{ from thin SVD } \tilde{Z}_B \tilde{Z}_A^\top = U \Sigma V^\top, \qquad s = \frac{\|\tilde{Z}_B\|_F}{\|\tilde{Z}_A\|_F}$$

Two details matter enormously for representation engineering:

1. **Pure orthogonal rotation + global spread outperforms unconstrained regression and MLPs.** Ridge regression without rescaling, whitened rotation, and trained MLPs significantly beat orthogonal rotation in only **7%** of comparisons (and trained MLPs / unrescaled ridge are significantly *worse* in 11/20 model pairs). Even **least-squares scalar scaling** never significantly beats Frobenius spread matching (and is significantly worse in 13/20 pairs) because least-squares shrinks mapped norms toward the origin when cross-model correlation is $<1$. Preserving the recipient manifold's native radial shell is functionally essential.
2. **Even zero-pair alignment largely works.** Replacing supervised Procrustes with **unpaired Wasserstein Procrustes** retains a median **87%** of supervised rotation accuracy.

### 3.2 Unpacking the "256 dimensions" claim accurately

It is important to state Hazy Research's exact 256-dimension finding carefully (avoiding overstatement):

- Across 12 base LLMs whose native hidden widths range from **1,536 to 5,120 dimensions**, projecting each LLM's keys onto its **top 256 principal components** (setting discarded recipient components to their training mean) and fitting the orthogonal rotation solely in $\mathbb{R}^{256}$ retains a **median 74% of the full-dimension rotation's transfer accuracy**.
- The full rank-accuracy curve shows a sharp knee: **16 PCs $\to$ 4%**, **256 PCs $\to$ 74%**, **512 PCs $\to$ 87%**, with diminishing returns beyond 256 dimensions.
- **Exact interpretation:** 256 dimensions is *not* lossless (26% of full-rotation factual transfer still lives in components $>256$, and 512 PCs reaches 87%), *and* it was measured on 16-relation factual entity keys rather than general-purpose corpus retrieval. Yet the fact that **5–17% of ambient LLM width** carries three-quarters of cross-family functional transfer — and chains across three distinct models ($A \to B \to C$) at **99% transitivity** (40/47 chains $\ge 95\%$, min 92%) — is strong evidence that independently trained models share a **low-dimensional orthogonal gauge orbit** embedded inside a much higher-dimensional model-specific ambient space.

### 3.3 Two underappreciated findings from *Plato's Key* that directly hit our work

1. **The 10× divergence between `mKNN` and functional transfer.** Selecting swap layers $(\ell_A, \ell_B)$ using Huh et al.'s `mKNN` yields only **4.5% median transfer accuracy** (vs. **41%** when selected by validation transfer). Why? `mKNN` peaks in the **first 5% of recipient depth** (where tokenization / lexical neighborhood geometry is nearly identical across models), whereas functional factual keys peak at **22–38% of depth** — precisely matching Doshi et al.'s middle-layer belief-propagation peak (`0319`) and Lan et al.'s middle-layer SAE universality peak (`0322`). **Lesson for `latent-labs`:** passive geometric similarity (`mKNN`, CKA) can select the *wrong* layer or representation if you care about functional downstream utility.
2. **Dark memories as coordinate misalignment, not weight absence.** Of 2,600 facts known to a donor LLM but missed by a recipient on a direct prompt, **56% (1,463)** are still latent inside the recipient's weights (*dark memories*), and swapping in the rotated donor key recovers **18% (267)** with zero weight edits (controls $\le 1.1\%$). Representation failures can be *geometric* — the right memory exists, but the model's own encoder lands the query outside the key's retrieval basin.

---

## 4. Resolving the 2026 Debate: The Convergence Matrix

At first glance, 2026 PRH papers appear to contradict each other: *Plato's Key* (`0313`) and *JEPA PRH* (`0314`) celebrate near-orthogonal convergence, while *An Aristotelian View* (`0173`) and *Back into Plato's Cave* (`0316`) report that global and scaled cross-modal alignment largely collapse. Reading them together resolves the contradiction cleanly along **three axes** — modality, spatial granularity, and what is being compared:

| Regime | Coarse / Macro Structure (continents, $H_0$ skeleton, ~100–2K rooms) | Fine-Grained Local Structure ($k=15$ neighbors at $N = 10\text{M}\text{–}100\text{M}$) | Metric / Coordinate Geometry (exact pairwise distances, ambient coords) | Functional / Causal Interchangeability (swapping states, docking into frozen heads) |
|---|---|---|---|---|
| **Same modality, different architectures/families** (e.g., Llama $\leftrightarrow$ Qwen $\leftrightarrow$ Gemma; Jina $\leftrightarrow$ Qwen3 $\leftrightarrow$ MiniLM; DINOv2 $\leftrightarrow$ CLIP/SigLIP) | **Strong convergence** (`0317` $H_0$, `0315` `vec2vec`, `0313` chaining 99%). | **Moderate–Strong** within shared training distribution; degrades in low-frequency tails (`0318` noise law) and objective mismatches (DINO visual vs. CLIP semantic). | **Weak raw / Strong up to $s R \in \mathbb{R}_+ \times O(r)$** in top $r \approx 256\text{–}512$ PCs after centering + Frobenius spread matching (`0313`, `0318`). | **High** (**73%** of self-swap in LLMs via 1 rotation, `0313`; up to **0.92 cos** unpaired in text encoders, `0315`). |
| **Cross-modal, standard contrastive or next-token models** (e.g., DINOv2 $\leftrightarrow$ LLM; SigLIP2 image $\leftrightarrow$ text) | **Moderate convergence** (survives null calibration in `0317` $H_0$; coarse categories survive in `0316`). | **Collapses at scale** (**13.5% $\to$ 0.8%** `mKNN`@10 from 1K to 15M in `0316`; modality-specific *Umwelten* dominate). | **Fails raw** due to InfoNCE modality gap (`0231`) and non-diagonal Laplacian eigenmodes (`0321` Sarkar $<0.05$). | **Works for retrieval/ranking** (offset cancels, `0232`), **fails for naive joint k-NN maps** (modality islands). |
| **Cross-modal, "Good-View" JEPAs** (`0314` Balestriero & LeCun) | **Provably convergent** up to single $R \in O(d)$ under shared scene views. | **Stronger than 72B LLMs** at 109M scale (`0314`), though 15M-scale *Plato's Cave* stress test remains untested! | **Exact up to single $R \in O(d)$** in theory; no InfoNCE inter-cone gap! | **High** (1 rotation $\to$ **0.838 CIDEr** COCO captioner; **64%** pair-free ImageNet-100 top-5). |

This matrix also reconciles our own **`latent-basemap` empirical record**:
- Why our **2026-10-27 draw reassessment** found large 2D Procrustes residuals (**RMS 0.62–0.89** of reference radius) even across disjoint 2M draws of the *same* encoder: 2D metric coordinates are non-canonical gauge choices (`0317`), even when neighborhood retrieval (`FFR`) agrees within 0.4–0.5 points.
- Why our **MONET / NeoMME / SigLIP 2** joint image+text maps islanded (`0231`, `0232`) despite `recall@1 = 0.883`: InfoNCE preserves an inter-cone offset and dense within-modality neighborhoods dominate fine k-NN (`0316`).
- Why **chained centroid maps** (`basemap-ruler-20261109`, `hunt-tiles-20261122` E3 skeleton cuts) and **local surgery** (`local-surgery-20261123`) succeeded at 20M–104M scale: decoupling a stable **macro-continent frame** (~140–2,000 rooms) from **local room geometry** matches the exact boundary between what is globally stable and what is locally sensitive.

---

## 5. What Could It Mean to Map Global Representations? Four Cartographic Paradigms

If we take the 2026 PRH literature seriously — respecting both the *Plato's Key* / *JEPA* breakthroughs and the *Aristotelian* / *Plato's Cave* limits — "mapping global representations" stops meaning a vague universal 2D scatter plot and crystallizes into **four distinct, testable architectures** for the latent-verse.

### Paradigm 1: Model-Agnostic Basemap Docking via a Canonical 256-D Platonic Substrate

**The current bottleneck in `latent-basemap`:** Every basemap, centroid tree (`e-means` $2^{15}\text{–}2^{20}$), Hunt world (~1,800 named rooms, KTX2 atlases), Lance IVF index, and SAE dictionary is tightly coupled to a single frozen encoder (`all-MiniLM-L6-v2`, `jina-v5-nano`, `DINOv2 PCA-768`, `DenseOn`). When a better model releases (e.g., `Qwen3-Embedding-0.6B` replacing `jina-v5-nano`, or `DINOv3` replacing `DINOv2`), the entire cartographic stack must be rebuilt from scratch.

**The PRH / *Plato's Key* reframing:**
- Treat a frozen basemap's top $r \approx 256$ principal components (or a multi-model Generalized Procrustes consensus space $\mathcal{P}_{256}$) as a **canonical coordinate datum** (analogous to WGS84 in geographic cartography).
- To dock a **new encoder $B$** onto a frozen basemap built on **encoder $A$**, embed only $N_{\text{anchor}} \approx 5\text{K–}50\text{K}$ shared anchor items (or run zero-pair Wasserstein Procrustes / `vec2vec`), compute the closed-form map $\hat{z}_A = \mu_A + s R (z_B - \mu_B)$ in $\mathbb{R}^{256}$ (or full width), and project $B$'s corpus directly through $A$'s frozen centroid tree and basemap head.
- **Crucial tie-in to Local Surgery (`local-surgery-20261123`):** Docking will not be 100% lossless — where encoder $B$ captures fine-grained distinctions encoder $A$ missed (e.g., code/math nuances in `Qwen3` vs. `MiniLM`, or semantic art categories in `SigLIP 2` vs. `DINOv2`), the Procrustes residual $\|z_A - \hat{z}_A\|$ or `fit_all` novelty margin will spike! That turns **Local Surgery** into a **differential cross-model upgrade protocol**: keep 90%+ of untouched world rooms byte-identical under the docked rotation, and run local surgery *only* on the rooms where the new encoder discovers genuinely new structure!
- **Why 256 dimensions matters operationally:** Our `basemap-design-space/round2` already showed compact 96D serving saves 62% of bytes and 83% of search latency, while MONET already runs on `PCA-768`. Finding the exact **quality–transfer–storage knee** across $r \in \{64, 96, 128, 256, 384, 512\}$ tells us whether a **256-d fp16 / int8 canonical substrate** is the sweet spot that serves *both* fast retrieval and lossless cross-model chaining.

### Paradigm 2: The "Macro-Atlas + Umwelt Zoom" Architecture (Reconciling *Structure over Geometry* and *Plato's Cave*)

**The insight:**
- You et al. (`0317`) prove that **global spanning structure ($H_0$ skeleton)** converges across models and even across modalities.
- Koepke et al. (`0316`) prove that **fine-grained $k=10$ neighborhoods** diverge across modalities at 15M+ scale (*Umwelten*).
- Meanwhile, `latent-basemap` + `latent-hunt-lab` *already* factor worlds into **two levels**: ~138–1,898 named **macro-rooms/containers** (E3 map-aligned cuts) and fine **local leaves/placements** (`micro_source10` over $2^{18}\text{–}2^{20}$ centroids).

**What this enables:**
- **One shared Platonic Macro-Atlas at the continent/room level** (e.g., a consensus layout of ~200–2,000 coarse rooms computed from the average / Generalized Procrustes consensus of `DINOv2 + CLIP + SigLIP 2 + captions` on MONET, or `Jina + Qwen3 + MiniLM` on FineWeb-Edu), giving every semantic continent a **model-independent address and name**.
- **Switchable *Umwelt* lenses inside each room:** When a user zooms into a room in Latent Scope or Hunt Lab (say, *"Renaissance portraiture"* or *"Cellular microscopy"*), they can toggle between the **DINOv2 lens** (organized by pose, lighting, and visual texture), the **SigLIP 2 lens** (organized by semantic subject and style), or the **Text-caption lens** (organized by linguistic description) — all anchored inside the *same* macro-room footprint!
- Instead of fighting Koepke et al.'s *Umwelten* divergence by forcing incompatible $k=15$ neighborhoods into one flat 2D plane, **Macro-Atlas + Umwelt Zoom makes cross-model disagreement legible and navigable**.

### Paradigm 3: Differential Platonic Cartography & Sparse Concept Bridges (`latent-sae` $\times$ `latent-basemap`)

**The insight:** Combine three 2026 findings:
1. Bangachev et al. (`0318`): alignment is governed by **word/concept frequency** (dense high-frequency core vs. noisy long tail) and **linear object–attribute structure**, where **SAE sparse codes align better cross-modally than dense vectors**.
2. Gerasimov et al. (`0176`): even across seeds of one model, **concept-level features are stable** while **surface-trigger features are unstable** yet span reproducible low-rank subspaces.
3. Doshi et al. (`0319`): multilingual models separate **neighborhood similarity** from **coordinate alignment** (which depends on code-switching).

**What this enables:**
- **Platonic Consensus Heatmaps on existing basemaps:** Color every room of our FineWeb-Edu or MONET basemap by **null-calibrated cross-model agreement** (e.g., local `mKNN` between `Jina v5 nano` and `Qwen3-Embedding-0.6B`, or between `DINOv2` and `SigLIP 2`, plus Procrustes residual norm). This turns the basemap into a scientific instrument answering: *"Where in human knowledge/visual space do AI models genuinely see the same reality, and where is model choice decisive?"*
- **Zero-shot `latent-taxonomy` label transfer:** If we rotate `MiniLM`'s 49K SAE decoder atoms into `Jina`'s 98K space (or align them in a shared 256-d Platonic subspace + co-activation correlation, `0322`), we can test whether human/LLM-curated feature labels transfer across models without re-labeling 98K features from scratch — and test Bangachev et al.'s claim that **mapping via sparse SAE codes improves cross-model docking over dense vectors**.
- **20-Language Platonic Map:** Using our existing 20-language FineWeb2 `jina-v5-nano` embeddings, measure whether different languages island in raw Jina coordinates (`alignment` failure) while sharing neighborhood geometry (`similarity` success, `0319`), and whether per-language centering + orthogonal Procrustes collapses 20 language islands into one unified multilingual semantic atlas!

### Paradigm 4: Extending Basemaps to Internal LLM World States, Dark Memories, and Good-View JEPAs

**The insight:**
- Almost all `latent-basemap` work today maps *frozen retrieval embeddings*. Yet *Plato's Key* (`0313`) shows that inside generative LLMs, **22–38%-depth hidden states** carry an orthogonally interchangeable, 256-d factual key geometry — and **56% of factual misses are dark memories** where the key simply landed in the wrong coordinates!
- Meanwhile, Balestriero & LeCun (`0314`) prove that **good-view JEPAs** converge up to a single orthogonal rotation without the contrastive InfoNCE modality gap (`0231`), reaching stronger vision–language alignment at **109M parameters** than 72B next-token LLMs.

**What this enables:**
- **Cartography of Dark Memories:** Project the shared 256-d key space of 4–6 base LLMs (jointly aligned via Generalized Procrustes Analysis) onto a 2D/3D basemap, and render **displacement arrows** from each recipient's *failed key* to the donor's *rotated rescuing key*. Do dark memories systematically fall into low-density gaps, wrong semantic basins, or norm-collapsed shells? And can a recipient's own key be "repaired" geometrically (e.g., nudged toward its local Platonic neighborhood centroid) without needing a donor model?
- **Curing the Multimodal Islanding Problem with Good-View JEPAs:** Our earlier MONET/NeoMME experiments proved that contrastive dual-encoders (`CLIP`, `SigLIP 2`) island in joint image+text basemaps (`0231`, `0232`). Because unimodal good-view JEPAs converge up to a *single orthogonal rotation* (`0314`), training a compact ~100M good-view text JEPA on captions/paraphrases and rotating it into frozen `DINOv2` space via closed-form Procrustes is a clean, falsifiable test of whether **JEPA + 1 rotation produces the first non-islanding joint image+text basemap**.

---

## 6. Concrete Research Opportunities for GSV (RTX 5090, 32 GB VRAM)

GSV is unusually well-positioned to run high-signal PRH $\times$ Basemap experiments **immediately**: we have an **NVIDIA RTX 5090 (32 GB VRAM)**, **123 GB RAM**, **16-core Ryzen 9 9950X**, **467 GiB free on `/data` + 865 GiB free on `/data2`**, and **multi-encoder paired datasets + trained SAEs already sitting on NVMe**.

Every experiment below incorporates three **non-negotiable methodological guards** from the 2026 literature:
1. **Permutation null-calibration** (`0173`) on all CKA / Procrustes / `mKNN` / $H_0$ scores;
2. **Multi-scale pool sweeps** ($N \in \{1\text{K}, 10\text{K}, 100\text{K}, 1\text{M}, 10\text{M}+\}$, `0316`) so sparsity artifacts at $N=1\text{K}$ are never mistaken for 10M-scale alignment;
3. **Functional basemap evaluation** (`B15`, `B100`, `B400`, `B2000`, room purity, surgery cost — `0313`), never passive `mKNN` alone.

---

### Experiment E1 — *Plato's Key for Basemaps*: Zero-Retrain Model Docking & the 256-D Substrate Curve *(Highest immediate ROI)*

- **Question:** Can we dock a brand-new embedding model onto a frozen basemap + centroid tree via closed-form orthogonal Procrustes + Frobenius scale (`0313`), where is the PCA rank knee ($r \in \{32, 64, 96, 128, 256, 384, 512, \text{full}\}$), and how much remaining gap does Local Surgery (`local-surgery-20261123`) close?
- **Existing GSV Assets (zero new downloads needed):**
  - **Text (paired FineWeb-Edu 500-token chunks):**
    - `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/` (768-d, 38 GB)
    - `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/` (1024-d, 3.0 GB)
    - Additional models cached in `gsv:/data/hf/hub/` (`nomic-embed-text-v1.5`, `all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `potion-base-8M` / `blink-8M`) for 100K–1M multi-model alignment & $A \to B \to C$ chaining!
  - **Vision (paired MONET images):**
    - `gsv:/data2/monet/random-2m/` (DINOv2 PCA-768), `gsv:/data2/monet/random-clip-4m/` (CLIP ViT-B/32 512-d), `gsv:/data2/monet/siglip-random-2m/` (SigLIP 2 So400m), `gsv:/data2/monet/sscd-clip-4m/` (SSCD).
- **Arms to compare:**
  1. Closed-form **Orthogonal Procrustes + global Frobenius scale** (`0313`) fit on $N_{\text{anchor}} \in \{1\text{K}, 5\text{K}, 25\text{K}, 100\text{K}\}$ shared items.
  2. **PCA-$r$ compressed Procrustes** sweeping $r \in \{32, 64, 96, 128, 256, 384, 512, \text{full}\}$, plus **3-model chaining** ($A \to B \to C$ vs. direct $A \to C$).
  3. **Controls:** least-squares scalar scale, ridge regression (raw vs. rescaled), whitened Procrustes, **Anchor Relative Representations** (`0320`, $m \in \{256, 512, 1024\}$), and **unpaired Wasserstein Procrustes** / lightweight `vec2vec` (`0315`).
  4. **Hybrid arm:** Docked rotation + **Local Surgery (`fit_all`)** triggered only on high-Procrustes-residual rooms.
- **Metrics:** Functional retrieval on frozen Model-$A$ basemap/centroids (`B15`, `B100`, `B400`, `B2000` measured against Model-$B$'s *own* exact k-NN truth, and against Model-$A$'s truth), room-assignment agreement, and % of world rooms needing surgery.
- **Estimated GSV cost:** **~1–2 GPU-hours, ~4 CPU core-hours, <5 GiB scratch.**
- **Decision gate:** If PCA-256 Procrustes docking retains $\ge 85\%$ of native `B400` and $\ge 75\%$ of native `B15` across `Jina ↔ Qwen3` (or closes within 2 pts after surgical repair of $<15\%$ of rooms), a **256-d canonical docking adapter** becomes a first-class primitive in `latent-basemap` and `latent-scope`.

---

### Experiment E2 — *The Scale Horizon of Platonic Alignment*: Testing *Plato's Cave* & *Structure over Geometry* at 1K $\to$ 20M Scale

- **Question:** As corpus size scales from $N = 1\text{K}$ to $N = 20\text{M}$, where exactly does cross-model alignment hold vs. collapse for (a) **same-modality cross-architecture** (`DINOv2 ↔ CLIP ↔ SigLIP 2`, `Jina ↔ Qwen3`) vs. (b) **cross-modal** (`NeoMME` / `SigLIP 2` image $\leftrightarrow$ caption)? Does **global $H_0$ macro-room skeleton overlap** (`0317`) stay high even when fine $k=15$ `mKNN` collapses (`0316`)?
- **Existing GSV Assets:**
  - `gsv:/data2/monet/` (paired DINOv2 / CLIP / SigLIP 2 up to millions of rows; `neomme-pairs-500k/` for image+caption pairs).
  - `gsv:/data/embeddings/fineweb-edu-sample-10BT-chunked-500-{jina-v5-nano,qwen3-0.6b}/`.
- **Protocol:**
  - Sweep reference pool size $N \in \{1\text{K}, 10\text{K}, 100\text{K}, 1\text{M}, 4\text{M}, 20\text{M}\}$.
  - At every $N$, compute **permutation null-calibrated** (`0173`, $K=200$ permutations):
    1. Fine local `mKNN` ($k \in \{10, 15, 100\}$);
    2. Coarse **room-level overlap** (agreement of top-150 and top-1,800 e-means macro-containers);
    3. Global **$H_0$ skeleton overlap** (`0317`, MST connectivity over coarse room centroids);
    4. **Latent Functional Map** diagonal dominance (`0321`) over the 1,024-centroid graph Laplacian (revealing the exact eigenfrequency cutoff where encoders diverge!).
- **Estimated GSV cost:** **~2–3 GPU-hours (FAISS/cuVS k-NN), ~10 CPU core-hours, <10 GiB scratch.**
- **Decision gate:** Directly measures the exact **scale & granularity boundary** for **Paradigm 2 (Macro-Atlas + Umwelt Zoom)** — telling us the exact room count $K^*$ (e.g., 200 vs. 2,000) where a shared multi-encoder macro-atlas is statistically invariant.

---

### Experiment E3 — *Differential Platonic Cartography & Sparse SAE Alignment* (`latent-sae` $\times$ `latent-basemap` $\times$ 20 Languages)

- **Question:**
  1. *(Bangachev et al. `0318` + Lan et al. `0322` test):* Do sparse SAE representations align **better** across models (`all-MiniLM-L6-v2` 49K SAE $\leftrightarrow$ `jina-v5-nano` 98K SAE) than raw dense embeddings, and can rotated SAE subspaces transfer `latent-taxonomy` labels zero-shot?
  2. *(Spatial frequency law):* On a global FineWeb-Edu or MONET basemap, where do models agree vs. diverge? Does per-room cross-model divergence track **corpus frequency, local intrinsic dimension (`0285`), and hubness (`0284`)**?
  3. *(Doshi et al. `0319` multilingual test):* Across our **20 languages of FineWeb2** (`gsv:/data/embeddings/fineweb2-*-chunked-500-jina-v5-nano/`), how much of cross-lingual separation on the basemap is removable **coordinate misalignment** (fixable by per-language centering + Procrustes) vs. true semantic divergence?
- **Existing GSV Assets:**
  - Trained SAEs in `gsv:/data/hf/hub/`: `enjalot/sae-all-MiniLM-L6-v2-stagej-49K`, `enjalot/sae-jina-v5-nano-multilingual-98K`, plus `nomic-embed-text-v1.5` SAEs.
  - 20-language FineWeb2 embeddings: `gsv:/data/embeddings/fineweb2-*-chunked-500-jina-v5-nano/` (~38–76 GiB already on disk!).
- **Protocol:**
  - Extract dense vectors + top-$k$ SAE sparse codes on 200K shared FineWeb-Edu chunks (re-embedding the same chunk IDs with MiniLM + Jina if needed — takes <5 min on RTX 5090!).
  - Compare null-calibrated `mKNN`, subspace overlap (`0176`), and Procrustes transfer accuracy for **raw dense** vs. **centered/normalized dense** vs. **SAE sparse codes** vs. **SAE denoised reconstructions**.
  - Render an interactive **Platonic Agreement Overlay** on a Latent Scope / Moonshine basemap coloring rooms by consensus vs. divergence, and run the 20-language per-language centering + Procrustes alignment diagnostic on FineWeb2.
- **Estimated GSV cost:** **~2–3 GPU-hours, ~8 CPU core-hours, <10 GiB scratch.**
- **Decision gate:** Tests whether `latent-sae` dictionaries act as a **universal cross-model Rosetta Stone** (validating `0318` on sentence embeddings) and whether simple per-language centering/Procrustes unlocks a much cleaner multilingual FineWeb2 basemap.

---

### Experiment E4 — *Mapping Plato's Key & Dark Memories* on GSV (Internal LLM Representation Cartography)

- **Question:** What does Hazy Research's **256-d shared LLM factual key space** actually *look like* as a 2D/3D basemap, and what is the **spatial geometry of dark memories** and **layer-by-layer convergence** (5% depth `mKNN` peak vs. 22–38% depth functional peak)?
- **Feasibility on GSV (RTX 5090 32 GB):** Easily runs 1.5B–9B base LLMs in bf16 sequentially (`Qwen2.5-1.5B`, `Qwen2.5-7B`, `Llama-3.2-3B`, `Llama-3.1-8B`, `Gemma-2-2B/9B`, `Mistral-7B`, `Granite-3.1-2B`). Extracting hidden states across ~8,800 factual prompts (e.g., CounterFact / LRE / Wikidata 16-relation suite) takes ~3–5 minutes per model on a 5090!
- **Unique `latent-labs` contributions beyond Hazy's blog post:**
  1. **Joint Generalized Procrustes 256-D Atlas:** Align 5–6 base LLMs into one **shared canonical 256-d space** (Hazy's Figure 6 open question!), build a basemap of all 8,800 entity keys colored by relation/domain, and verify multi-model chaining + consensus centroid accuracy.
  2. **Dark-Memory Vector Field:** Plot arrows on the basemap from each recipient's *missed* key $z_B^{\text{miss}}$ to the donor's *rotated rescuing key* $\hat{z}_B^{\text{donor}}$. Quantify whether rescued dark memories show systematic **norm collapse**, **wrong-relation drift**, or **local density displacement** — and test a **donor-free geometric rescue baseline** (replacing/nudging $z_B^{\text{miss}}$ using its *own* local basemap neighborhood or Doshi et al.'s layer-residual subtraction `0319`!).
  3. **Depth Trajectory Visualization:** Track a set of entities across layers $\ell = 1 \dots L$ in the aligned space to visually explain *why* `mKNN` peaks at 5% depth while functional key interchangeability peaks at 22–38% depth.
- **Estimated GSV cost:** **~4–6 GPU-hours (including model pulls to `gsv:/data/hf/`), ~25–40 GiB HF cache (reclaimable), <2 GiB analysis artifacts.**
- **Deliverable:** High-impact interactive Moonshine / Latent Scope explorable essay + `latent-labs` campaign report directly extending the November 2026 *Plato's Key* result.

---

### Experiment E5 — *Good-View Text JEPA + Single Rotation*: Can We Build a Non-Islanding Joint Image+Text Basemap? *(Medium-horizon moonshot)*

- **Question:** Balestriero & LeCun (`0314`) proved that unimodal JEPAs trained on *good views* converge to the exact same representation up to a single orthogonal rotation — without the InfoNCE inter-cone modality gap (`0231`). If we train a **~100M good-view text JEPA** on GSV (using multi-caption image datasets / diverse paraphrases of the same scene as positive views) and apply **one closed-form Procrustes rotation** into frozen **DINOv2 (PCA-768)** or **MONET** space, does the resulting joint image+text 2D/3D basemap **genuinely interleave modalities** where `SigLIP 2` and `NeoMME` islanded?
- **Existing GSV Assets:** `gsv:/data2/monet/neomme-pairs-500k/`, `gsv:/data2/monet/random-2m/` (DINOv2), `gsv:/data/hf/hub/models--google--siglip2-so400m-patch16-256`, plus COCO / Flickr30k / multi-caption subsets (small download, <5 GB).
- **Controls:**
  1. Frozen `SigLIP 2` raw vs. per-modality centered joint map (known islanding baseline, `0231`).
  2. Frozen `DINOv2` + Procrustes-rotated `Qwen3-Embedding` / `Jina v5 nano` (contrastive text encoder baseline).
  3. Frozen `DINOv2` + Procrustes-rotated **109M Good-View Text JEPA** (Balestriero & LeCun arm).
- **Metrics:** Cross-modal modality-mixing fraction inside $k=15$ / $k=100$ basemap neighborhoods, median matched-caption rank in the joint 2D/3D map (was ~54K in NeoMME exp-2!), within-image `B15/B400` retention, AND Koepke et al.'s scale sweep ($N = 1\text{K} \to 500\text{K}$) to test whether good-view JEPA resists *Plato's Cave* collapse at scale!
- **Estimated GSV cost:** **~10–20 GPU-hours on RTX 5090** (100M text encoder training on 150K–1M multi-caption views is fast in bf16 on a 5090), **<15 GiB disk.**
- **Decision gate:** Even a negative result (if good-view JEPA still islands or collapses at $N=500\text{K}$) is a publishable stress-test directly intersecting Balestriero & LeCun (`0314`) and Koepke et al. (`0316`); a positive result would solve one of `latent-basemap`'s oldest open problems — true multimodal cartography.

---

## 7. Recommended Sequencing on GSV

| Priority | Experiment | Compute / Time | Risk | Payoff for `latent-basemap` & `latent-labs` |
|---|---|---|---|---|
| **1 (Start here)** | **E1: Model Docking & 256-D Curve** (`Jina ↔ Qwen3`, `DINO ↔ CLIP ↔ SigLIP 2`) | ~1–2 GPU-h | Very Low (all data on disk) | Immediately tests whether closed-form Procrustes + local surgery solves model upgrades and validates the 256-d substrate. |
| **2** | **E2: 1K $\to$ 20M Alignment Horizon** (`mKNN`, $H_0$ skeleton, Functional Map spectrum) | ~2–3 GPU-h | Low (all data on disk) | Establishes the exact room-count boundary for **Macro-Atlas + Umwelt Zoom** and settles *Plato's Cave* for same-modality encoders. |
| **3** | **E3: SAE Alignment & 20-Language Map** (`MiniLM` 49K vs `Jina` 98K + FineWeb2) | ~2–3 GPU-h | Low–Med (SAEs & 20 langs on disk) | Tests Bangachev et al. (`0318`) + Doshi et al. (`0319`) directly on our flagship `latent-sae` and multilingual assets. |
| **4** | **E4: Mapping Plato's Key & Dark Memories** (5–6 base LLMs in joint 256-d atlas) | ~4–6 GPU-h | Low–Med (model weights pull) | Timely, high-visibility extension of Nov 25 Hazy Research release; ideal interactive Moonshine essay. |
| **5 (Moonshot)** | **E5: Good-View Text JEPA Joint Map** (109M JEPA + 1 rotation into DINOv2) | ~10–20 GPU-h | Medium–High | Directly tests whether Balestriero & LeCun (`0314`) cures the contrastive modality gap (`0231`) in joint multimodal basemaps. |

---

## 8. Primary References Added to `latent-labs/research/markdowns/`

- [`0173-platonic-aristotelian-view.md`](../markdowns/0173-platonic-aristotelian-view.md) — Gröger, Wen, Brbić (ICML 2026, arXiv:2602.14486) *(existing)*
- [`0231-modality-gap.md`](../markdowns/0231-modality-gap.md) — Liang et al. (NeurIPS 2022, arXiv:2203.02053) *(existing)*
- [`0232-platonic-representation-hypothesis.md`](../markdowns/0232-platonic-representation-hypothesis.md) — Huh, Cheung, Wang, Isola (ICML 2024, arXiv:2405.07987) *(existing)*
- [`0313-platos-key-hazy-research.md`](../markdowns/0313-platos-key-hazy-research.md) — Cheng, Liu, Yau, Ré / Hazy Research (Nov 25, 2026)
- [`0314-proving-improving-prh-jepa.md`](../markdowns/0314-proving-improving-prh-jepa.md) — Balestriero, LeCun (Oct 2026, arXiv:2610.39302)
- [`0315-vec2vec-universal-geometry-embeddings.md`](../markdowns/0315-vec2vec-universal-geometry-embeddings.md) — Jha, Zhang, Shmatikov, Morris (NeurIPS 2025, arXiv:2505.12540)
- [`0316-back-into-platos-cave.md`](../markdowns/0316-back-into-platos-cave.md) — Koepke, Zverev, Ginosar, Efros (Apr 2026, arXiv:2604.18572)
- [`0317-prh-structure-over-geometry.md`](../markdowns/0317-prh-structure-over-geometry.md) — You, Jang, Mo, Jung (Sep 2026, arXiv:2609.27252)
- [`0318-representation-alignment-linear-structure.md`](../markdowns/0318-representation-alignment-linear-structure.md) — Bangachev, Bresler, Polyanskiy (May 2026, arXiv:2605.28870)
- [`0319-theory-platonic-representations-lms.md`](../markdowns/0319-theory-platonic-representations-lms.md) — Doshi et al. (Oct 2026, arXiv:2610.07168)
- [`0320-relative-representations-latent-communication.md`](../markdowns/0320-relative-representations-latent-communication.md) — Moschella et al. (ICLR 2023, arXiv:2209.15430)
- [`0321-latent-functional-maps.md`](../markdowns/0321-latent-functional-maps.md) — Fumero et al. (NeurIPS 2024, arXiv:2406.14183) + Sarkar (2026, arXiv:2604.08579)
- [`0322-sae-feature-space-universality.md`](../markdowns/0322-sae-feature-space-universality.md) — Lan et al. (2024, arXiv:2410.06981)
- Additional papers synthesized inline: Kaushik et al. (Dec 2025, arXiv:2512.05117, *The Universal Weight Subspace Hypothesis*); Li et al. (Aug 2026, arXiv:2608.23720, *Platonic Representation Hypothesis on World Models*); Lähner & Moeller (UniReps 2024, *On the Direct Alignment of Latent Spaces*).
