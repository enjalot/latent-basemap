# R0102 OOD diagnosis and diverse-Jina preregistration

**Machine:** GSV

**Assets:** `gsv:/data/latent-basemap/runs/round-0102/queue/artifacts/ood-r0101-150m/`,
`gsv:/home/enjalot/code/latent-labs/basemap-100m/review-0102-2026-07-29-02.md`,
`gsv:/home/enjalot/code/latent-labs/basemap-100m/round-0108-2026-07-29.md`

## What the accepted R0102 evidence says

R0102 evaluated projection into the English MiniLM balanced-150M map. These
were preregistered non-gating map-card diagnostics, not a universal-quality
claim:

| probe | probe FFR | matched-control FFR | retention | verdict |
|---|---:|---:|---:|---|
| science | 0.5198 | 0.5880 | 0.8840 | pass |
| Dadabase | 0.3752 | 0.5784 | 0.6487 | amber |
| code | 0.3358 | 0.5824 | 0.5766 | amber |
| TREC-COVID | 0.1600 | 0.6420 | 0.2492 | failure |
| Latin | 0.0824 | 0.5604 | 0.1470 | failure |

The matched controls make the two failures substantive. Latin's low raw FFR
is not caused by an unusually weak control denominator, and TREC-COVID's
control is the strongest of the five. Science passes under the same scorer
and transform implementation, arguing against a universal evaluation defect.
The embedding canaries, source mappings, dimensionality, and exact high-D
truth checks passed review.

## Geometry clues, and what they do not prove

The OOD coordinate clouds are often strongly anisotropic. The small-to-large
2D covariance-eigenvalue ratios are approximately:

| probe | OOD ratio | matched-control ratio |
|---|---:|---:|
| Dadabase | 0.1510 | 0.0957 |
| TREC-COVID | 0.0202 | 0.0949 |
| code | 0.0248 | 0.0937 |
| Latin | 0.0097 | 0.0942 |
| science | 0.0172 | 0.0934 |

Latin and code also shift far along the map's second axis, but anisotropy by
itself is not the explanation: science is similarly elongated and retains
0.8840 of control FFR. The accepted evidence establishes domain-dependent
projection loss, not a single causal mechanism. Plausible contributors are
training-support mismatch, the extrapolation behavior of the learned
parametric transform, and domain-specific local geometry. Separating those
requires controlled in-mix versus held-out panels under one embedding model,
not threshold changes to R0102.

## Consequence for the diverse-Jina atlas

Round 0108 therefore preregisters a stronger, cleaner OOD design before its
map exists:

- the labeled `pol_Latn` shard and selected probe rows are excluded from
  training, making it the headline source-group/language-label OOD cell
  (without claiming that incidental Polish text is absent from every general
  web source);
- its exact-high-D-neighbor recall@50 is compared with the median of 19
  same-size held-out in-mix-language panels;
- projection FFR remains visible but diagnostic-only because R0084 showed
  seed sensitivity larger than its old margin;
- Dadabase and TREC-COVID receive Jina-native explorable map cards but cannot
  silently replace the headline gate;
- a successful science-like probe cannot support a universal OOD claim, and
  one failed diagnostic cannot be repaired by weakening the registered gate.

R0108 is scoped to the reviewed historical raw/unprompted Jina embedding
inventory. A pass supports OOD quality only in that embedding convention; it
does not resolve transfer to the future production `"Document: "` convention
or make the atlas production-ready.

The headline design tests whether rows not used in training preserve the
training-independent semantic neighborhoods expected within the same held-out
language. It does **not**, by itself, establish that those rows attach to the
right part of the trained 25M atlas.

## Pre-outcome cross-atlas clarification

Before any R0107 map or R0108 score existed, R0108 added a second,
diagnostic-only cell for that stricter placement question. It compares 500
held-out Polish queries with a source-balanced 500-query in-mix control. For
each cell it computes exact fp32-cosine top-10 neighbors in the complete
24,948,663-row retained training universe, then measures whether those exact
training rows occur in the query's exact low-dimensional top-50 and top-0.1%
of the transformed atlas.

Interpret the two cells separately:

- headline pass plus cross-atlas weakness means the transform preserves local
  Polish geometry but places that geometry poorly relative to the trained
  atlas; this is not a global OOD success;
- weakness in both cells is stronger evidence of a general extrapolation
  failure for the held-out language;
- headline weakness with reasonable cross-atlas attachment would point toward
  the within-language probe construction or language-local distortion rather
  than simple absence of training support; and
- strength in both is encouraging for this one held-out language, but still
  cannot erase Dadabase/TREC-COVID failures or support a universal OOD claim.

The cross-atlas cell remains diagnostic-only because there is no reviewed
Jina-specific numeric threshold to preregister. Keeping it outside the frozen
gate avoids inventing a cutoff while still making the most decision-relevant
OOD evidence visible.
