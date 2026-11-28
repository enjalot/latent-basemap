# 2026-07-01 — Basemap atlas program: review, plan, and Week 0 CPU work

**Machine:** GSV (CPU only — 5090 untouched all day)
**Plan:** `latent-labs/guides/plan-basemap-atlas.md` (written today, linked from research-guide §2)

## Context

Full review of the basemap experimental history + literature ahead of a
~2-week program training publishable parametric-UMAP basemaps for specific
embedding models (primary: jina-v5-nano 768d; secondary: MiniLM-150M).
Review findings, eval-framing critique (within-subsample kNN, no
floors/ceilings, transductive headline numbers, corr-loss swamping the
UMAP BCE), and the stability playbook are all in the plan doc — not
repeated here. This log records what was *built and measured* today.

## Week 0 CPU work packages (4 Opus subagents, all landed, uncommitted in working tree)

**WP1 — consolidated eval harness.** `latent-basemap/basemap/eval.py`
(~730 lines) + `tests/test_eval.py` (17 passed). Map fidelity (full-corpus
kNN recall k∈{10,50}, T **and** C validated vs sklearn to 1e-6, Spearman
dist-corr, triplet accuracy, densMAP density corr), projection fidelity
(held-out query → true high-D NN among *training* corpus → 2D recall),
stability (Procrustes align + anchor kNN overlap + drift), Leiden cluster
metrics (cached), PCA/random-projection floors, per-point diagnostics
parquet, spatial T/C grid bins. CLI: `python -m basemap.eval score`.
Caveat: rank-based T/C on 5k subsample (O(m²) memory); kNN recall is
full-corpus. New deps `igraph`/`leidenalg`/`pytest` in .venv, **not yet in
requirements.txt**.

**WP2 — edge-list trainer + run persistence.** The `.npz` edge-list path
(the blocker for >300k rows and the 150M asset) is wired into
`ParametricUMAP.fit()` and `run_experiment.py` (NotImplementedError
removed): `datasets/edge_list_dataset.py` streams positive edges with
on-the-fly negatives, binary or probability targets, self-pair rejection
always on, optional `reject_neighbors` (leave off ≥ few M edges — builds a
Python set). Every run now persists `coords.parquet` (x,y + ls_index) +
`model.pt` by default (`logging.persist_run`) — the 2026-05 runs saved
neither, which is why nothing historical can be inspected. 22 tests pass.
Known costs at 150M: compressed npz arrays decompress to RAM once
(~8.8 GB/array; binary mode skips weights), per-epoch positive permutation
~17.6 GB int64.

**WP3 — space passports + matryoshka test.**
`experiments/space_passport.py`; results at
`gsv:/home/enjalot/code/latent-basemap/experiments/results/passports/`.

| space | mean cos | L_uniform | TwoNN ID | %var@2 | hub skew |
| --- | --- | --- | --- | --- | --- |
| minilm-384-fineweb | +0.03 | −3.83 | 39.0 | 5.1% | 1.8 |
| jina-v5-nano-768-en | +0.12 | −3.50 | 26.4 | 4.7% | 1.7 |
| jina-v5-nano-768-zh | +0.34 | −2.56 | 52.2 | 7.7% | **4.0** |
| jina-v5-nano-768-ar | +0.17 | −3.24 | 28.3 | 7.8% | 2.2 |
| mxbai-colbert-64-pile | **+0.89** | **−0.32** | 17.2 | **32.9%** | 2.8 |

- **Matryoshka truncation FAILS** the ≥90% gate: 256d recovers 67.3% of
  full-768 k=50 edges (128d: 51.4%); recall@10-of-50 96.2% → truncation OK
  for small-k lookup, not the training graph. **20M+ graph builds use full
  768d.**
- jina-en: near-isotropic, 4.7% var in top-2 PCs → global layout
  underdetermined → anchoring expected necessary (plan §4).
- **jina-zh outlier**: strong cone (+0.34) + heavy hubness (max in-degree
  1274) → test cosine/centering + mutual-kNN before the multilingual step.
- mxbai-64d numbers quantitatively confirm the wrong-substrate call on all
  2026-05 scale experiments.

**WP4 — inspection stack.** `experiments/export_latentscope.py`
(export-dataset / export-umap `--align-to` Procrustes / merge-metrics /
export-gallery); chunk↔embedding shard alignment for jina fineweb-edu
**verified** (matching per-shard row counts, asserted at build time).
Small-multiples gallery at `gsv:~/.agent/moonshine/basemap-gallery/`
(`http://gsv.local:8800/moonshine/basemap-gallery/`): manifest-driven
canvas grid, linked hover/click-pin by row id across panels, color-by
metric, shared [-1,1] extents (panels superpose). Screenshot-verified.

## latent-scope: ls-squad restored + Compare working

- `enjalot/ls-squad` pulled from HF via `ls-download-dataset` into
  `gsv:/data/latent-scope/ls-squad` (real SQuAD text, 20,958 rows;
  embedding-003 + umap-001 byte-identical to the basemap copies; umap-001
  provenance recovered: nn=100, min_dist=0.1). Added our aligned umap-002
  (PCA floor) + umap-003 (fresh umap-learn cosine).
- Built the web UI (`npm run production`, node 24 via nvm) and copied
  `web/dist/production/` → `latentscope/web/dist/` per build.sh; the
  long-running `ls-serve` on :5001 picked it up without restart.
  Verified by headless screenshot: Compare page renders both panes +
  relative-displacement coloring, zero console errors.
- `http://gsv.local:5001/datasets/ls-squad/compare/` and
  `/datasets/ls-squad/explore/scopes-001`.
- Filed generalizable UI features as latent-scope issues:
  [#131](https://github.com/enjalot/latent-scope/issues/131) color-by
  external per-point metric, [#132](https://github.com/enjalot/latent-scope/issues/132)
  shared selection across Compare panes.

## Next

1. Commit/review the Week 0 working-tree changes (incl. adding
   igraph/leidenalg/pytest to requirements.txt).
2. First GPU tasks: regenerate 2–3 reference seed-replicate runs (~80 min
   each) to feed stability metrics + gallery; lr=0.002 cached-200k probe;
   cuML ceilings ≥1M.
3. Phase 1 objective experiments on jina-en 200k–500k per plan §6, with
   full-768 graph builds (matryoshka ruled out).
