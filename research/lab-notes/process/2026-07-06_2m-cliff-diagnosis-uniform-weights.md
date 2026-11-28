# 2026-07-06 — 2M cliff diagnosis → the uniform-weight discovery + cuML validation

**Machine:** GSV (72h autonomous block, day 2). Triggered by owner question:
"how does cuML/RAPIDS do UMAP at scale — learn from or benchmark?"
**Assets:** `gsv:/data/latent-basemap/{2m_diagnosis,fuzzy_findings,cuml_findings}.json`,
renders/; cuML env `gsv:/data/latent-basemap/cuml-env` (+ `cuml_py` launcher).

## The 2M cliff diagnosis sweep — no single lever recovers fidelity

Chasing the G1 finding (distill+hold recall cliffs to 26% of ceiling at 2M).
All vs the 2M unanchored mn4 60ep control (recall@10 **0.0146**); ceiling 0.0351:

| lever | recall@10 | verdict |
| --- | --- | --- |
| epochs 6/30/60 | 0.0146 / 0.0188 / 0.0146 | non-monotonic — epochs HURT past 30 |
| batch 4× (coverage) | 0.0152 | null |
| pos_ratio 0.2→0.4 (balance) | 0.0148 | null |
| capacity 2× width (12.6M params) | **0.0185** | small +27%, only positive lever |
| weighted edge sampling | 0.0149 | **VACUOUS — see below** |

Undertraining is falsified (epochs hurt). Balance/coverage null. Capacity helps
marginally. On its face: a real architectural cliff.

## ⚠ The discovery: we have been training on UNIFORM-weight graphs, not UMAP fuzzy graphs

Before recording weighted-sampling as null, checked the weights: **every edge in
every testbed has weight exactly 1/k = 0.02.** `build_testbed.py` builds exact-kNN
edges but assigns uniform `1/k` weights, discarding the UMAP smooth-kNN membership
strengths. So weighted sampling over equal weights == uniform sampling (the map
was a pixel-match to the control — vacuous test).

**Implication is foundational, not local to the cliff:** the membership-strength
weighting at the heart of UMAP has been absent from every basemap run. Plausibly
reframes: (a) why mid-near was needed to fix collapse (it compensated for the
missing local weighting); (b) the old binary-target fix (with uniform 0.02
weights, `probability` targets were all ≈0 → no signal → binary was the only
thing that trained).

## Testing it properly — fuzzy weights OVER-ATTRACT with the current recipe

Rebuilt the 200k graph with umap-learn's reference `fuzzy_simplicial_set`
(k=50, cosine) → 14.1M edges, weights min 0 / med 0.075 / max 1.0 (real
variation). Two 200k runs on it:

| run | recall@10 | recall@50 | density | collapse_nn_ratio | verdict |
| --- | --- | --- | --- | --- | --- |
| fuzzy + weighted + mn4 + binary | 0.183 | 0.086 | 0.163 | 1e-4 | **collapse-inflated** |
| fuzzy + weighted + prob + no-mn | 0.160 | 0.086 | 0.246 | 1e-4 | **collapse-inflated** |

The "0.18 recall" (2.4× the 0.076 cuML ceiling) is a MICRO-COLLAPSE ARTIFACT,
caught by three tripwires: recall@50 < recall@10 (impossible for a valid map),
collapse_nn_ratio 1e-4, and renders (A = diffuse cloud + streaks, 30% unique grid
cells; B = giant clumped mega-blobs, span 187×276). Strong fuzzy edges (weight≈1)
get sampled/targeted so hard they pull points into tight clumps; our uniform-random
repulsion can't counter it. Rebalance probe (pos_ratio 0.05, 16 neg/pos) running.

**Verification discipline paid off twice today** — nearly celebrated a "2.4×
ceiling breakthrough" that was collapse; the recall@50<recall@10 tell was decisive.

## cuML validation (owner asked: is it a proper teacher?)

Stood up RAPIDS 25.02 (`cuml-env` + `cuml_py`; setup gotchas in its SETUP.md).
Validated cuML UMAP against our CPU umap-learn ceilings at 200k/500k:

- **Default (spectral init) is BROKEN**: flings ~130 pts to ±500, inverts density
  (−0.25), would be a silently corrupt teacher.
- **`init='random'` + `n_epochs=2000`** fixes it: recall 129%/126% of CPU ceiling
  at 200k/500k (5s / 20s vs CPU 10min / 9min).
- BUT density preservation degrades with scale (0.204 @200k → 0.051 @500k) — cuML
  ne=2000 trades density for recall. **Usable fast teacher / recall reference, NOT
  a faithful umap-learn clone; tune n_epochs per scale.**
- **Bonus:** cuML ne=2000 BEATS our ceilings → our ceilings (umap-learn default
  ~200ep) were UNDER-OPTIMIZED. Recalibrates all "%-of-ceiling" numbers (e.g. 200k
  mn4 0.083 was 141% of a weak ceiling, ~109% of the true 0.076); makes the 2M
  cliff DEEPER vs a proper reference. Core findings unchanged.

## Standing conclusion

The 2M cliff is real, but the diagnosis reframed it: the parametric pipeline never
used proper UMAP fuzzy weights. Fixing that is the live lead — but it needs the
repulsion rebalanced to avoid collapse (naive port over-attracts). Next: rebalance
sweep at 200k → if a healthy (non-inflated) map emerges that beats baseline, port
to 2M with a rebuilt fuzzy graph and re-run the cliff test. Multilingual (babel)
and w-frontier results from days 1–2 stand independently.
