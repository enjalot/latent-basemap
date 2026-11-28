# 2026-06-14 — Cross-seed stability (V3) + the decoder-UMAP question, resolved

**Machine:** GSV / RTX 5090
**Assets:** seed43/44 runs `colbert_answerai96_seed{43,44}_32K_..._20260614_*`;
control `jina_vanilla_topk_24K_k64_control_20260614_055122`;
`experiments/stability_analysis.py`, `/tmp/stability_96d.json`

## A. Cross-seed feature stability (V3)

Three 96d 32K matryoshka SAEs, identical except seed (42/43/44), 2B samples
each. Decoder rows unit-normalized; nearest-neighbour cosine of each feature to
the other seed's dictionary.

| pair | mean NN cos | frac ≥0.7 (near-twin) | frac ≥0.5 (loose) | decoder CKA |
| --- | --- | --- | --- | --- |
| 42↔43 | 0.491 | 4.7% | 30.9% | 0.002 |
| 42↔44 | 0.489 | 4.6% | 29.9% | 0.002 |
| 43↔44 | 0.490 | 4.6% | 30.5% | 0.002 |

**Only ~4.6% of features reproduce as near-twins across seeds; ~30% loosely;
decoder subspaces have ~zero linear CKA.** Consistent with Paulo & Belrose
(`research/markdowns/0139-…`, ~30% at their threshold) and, if anything, more
severe at the strict 0.7 cut. Validity rule confirmed: **individual feature
identity is largely seed-dependent — trust aggregate statistics (counts,
coherence fractions, retrieval) and explicitly-stable features, not specific
feature indices.** Every single-seed claim in the program inherits this caveat.

The near-zero CKA is itself consistent with the isotropy finding below: two
independent near-isotropic dictionaries tile the 96d sphere with no shared
low-rank structure.

## B. Decoder-UMAP question, resolved (P3 control)

The user's recurring question: *why does UMAP on SAE decoder directions show no
structure, when literature examples do? Am I doing something wrong?* Hypothesis
from `guides/plan-feature-umap.md`: matryoshka suppresses feature splitting →
isotropic dictionary → no UMAP structure; a vanilla TopK should show a fatter
NN-cosine tail (splitting families).

Matched-width head-to-head, both 24,576 latents on 768d jina pooled English,
same old recipe, only architecture differs:

| | NN median | NN p99 | frac ≥0.5 | frac ≥0.7 | pairwise cos std |
| --- | --- | --- | --- | --- | --- |
| vanilla TopK 24K | 0.232 | 0.481 | 0.7% | 0.0% | 0.049 |
| matryoshka 24K | 0.230 | **0.804** | **5.1%** | **1.7%** | 0.044 |
| random-unit baseline (768d) | ~0.14 | — | ~0 | ~0 | 0.036 |

**The hypothesis is refuted, informatively:**

1. **Both dictionaries are near-isotropic in the bulk** (NN median 0.23, just
   above the ~0.14 random baseline). The lack of decoder-UMAP structure is
   *not* architecture-induced — even vanilla TopK gives an isotropic dictionary
   on these embeddings.
2. **It's the opposite of the guess:** matryoshka has the *fatter* tail
   (p99 0.80 vs 0.48; 1.7% vs 0.0% of features with a ≥0.7 twin), not vanilla
   TopK. Matryoshka's nested prefixes *create* a small set of correlated
   cross-level feature families — by design — rather than suppressing splitting.
3. **Therefore the cause is the embedding space, not the SAE.** Contrastively
   trained sentence embeddings are uniformity-pressured on the hypersphere
   (`research/markdowns/0137-alignment-uniformity.md`,
   `0138-embedding-anisotropy.md`); an SAE tiling that space is isotropic
   regardless of architecture. Residual-stream SAEs in the literature inherit
   the anisotropy/privileged-basis of the residual stream, which these
   embeddings deliberately lack.

**Answer to the user: you are not doing anything wrong.** The decoder dictionary
genuinely has no macro-structure for UMAP to find; the avg-top-activation and
co-activation maps (which project features back into the data manifold) are the
correct tools, not a workaround. This holds for any architecture on contrastive
embeddings.

**Bonus for the matryoshka-taxonomy plan:** matryoshka's 1.7% of ≥0.7-correlated
pairs are exactly the cross-level nested families — the parent/child candidates
that `guides/plan-matryoshka-taxonomy.md` wants to surface. Its tail is a
feature, not a bug, for building the hierarchy.

## Follow-ups

- Render the two decoder UMAPs side by side for the moonshine writeup (the
  visual confirmation of "both are mush").
- The matryoshka correlated-pair set is worth extracting directly as the
  hierarchy seed for the taxonomy plan (skip co-activation for those edges).
