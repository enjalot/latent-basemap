# Publication plan: latent-basemap as the public home (owner-directed 2026-08-16)

**Status: PLAN. Drafting can start now; headline numbers wait on R0267 terminal
and the owner's 100M decision.** latent-basemap becomes the repo people arrive
at to (a) use the trained models, (b) train their own basemaps, (c) read the
paper and its interactive companions. latent-labs stays the lab notebook; the
public story lives in latent-basemap.

## Deliverables at a glance

| # | deliverable | home | blocked on |
| --- | --- | --- | --- |
| D1 | README (use + train + cite) | `latent-basemap/README.md` | nothing — draft now |
| D2 | gh-pages site: demo maps (viewer + packs) | `latent-basemap` gh-pages | publish-profile packer, GCS deep points (queued PLAN6 items) |
| D3 | Moonshine article: interactive paper | gh-pages `/paper/` | paper draft (D6) |
| D4 | Moonshine article: concepts explainer ("how a basemap is built") | gh-pages `/concepts/` | nothing — draft now |
| D5 | Moonshine article: UI explainer ("reading the map") | gh-pages `/ui/` | viewer publish (D2) |
| D6 | The paper (arXiv PDF) | gh-pages `/paper.pdf` + arXiv | 100M flagship results for headline; most sections draftable now |
| D7 | Trained models on HF (encoder heads + ONNX) | `hf:enjalot/...` | owner naming/license call |

## D6 — the paper (the spine; everything else derives from it)

**Working title candidates** (owner picks): "Basemaps: Stable Parametric
Projections of Embedding Space at 100M Scale on One GPU"; "A World Map for an
Embedding Space". The noun "basemap" (borrowed from cartography) is the brand —
keep it in the title.

**Thesis.** A parametric UMAP head trained once over a large, mixed corpus
gives an embedding space a *stable world map*: any new text lands on the same
frame in milliseconds, with no graph construction, at any later time. We show
(1) a training recipe that holds map quality flat from 2M to 100M rows on a
single consumer GPU, (2) calibrated instruments that make "map quality"
measurable and gateable, and (3) a distribution format + in-browser projection
that makes the maps usable by anyone with a static file host.

**Section outline** (with evidence status):

1. **Introduction.** The basemap concept: separation of the *frame* (train
   once, keep stable) from the *data* (project forever). Contrast with
   per-dataset UMAP runs whose frames are throwaway. The "teleport" property:
   text → coordinates in ms, in the browser. [draft now]
2. **Related work.** Neighbor-embedding lineage (t-SNE → LargeVis → UMAP →
   parametric UMAP), GPU implementations (cuML, out-of-core cuVS), attraction–
   repulsion analyses (UMAP's true loss, heavy-tailed kernels, PaCMAP), and
   large-map visualization systems (Nomic Atlas, deepscatter-style tooling,
   latent-scope). [draft now]
3. **Method — the recipe.** Architecture (ResidualBottleneckMLP 384→2048→2,
   11.8M params); exact-k15 fuzzy graph via out-of-core cuVS NN-descent
   (recall@15 receipts vs brute-force truth); the four-field treatment: umap
   output kernel (a,b fit at min_dist 0), dose (draws/edge as the unit of
   training budget), fog-targeted negative reweighting (fneg: BCE up-weight of
   negatives at [0.1,0.4]×p90 map radius — the only repulsion-class lever we
   found that clears low-density fog without collapsing), uniform edge
   sampling. Host-int8 residency (int8 rows + fp16 scales, per-row) for
   substrates past the fp32 VRAM ceiling, with the bit-exactness and map-level
   fidelity evidence. [sealed evidence: R0265/R0266 + sandbox program]
4. **Instruments and protocol** (a methods contribution in its own right):
   collapse r10·√N with its packing-law derivation and per-family calibration
   law; fog (low-density mass, fail-closed on degeneracy); purity k256/k1024;
   held-out FFR. The rounds protocol: pre-registration, sealed receipts,
   review, non-vacuous gates (every gate must be failable), per-family floors
   (never cross-family). Honest incident reporting as a feature: the sampler
   catch, the effects-not-absolutes lesson. [sealed: R0263/R0264/R0265]
5. **Experiments — the scale ladder.** 2M → 6.25M → 12.5M → 25M → 50M → 100M
   on one RTX 5090. The drift question: does the collapse statistic drift to
   the floor with N? The saturating-relaxation analysis (joint fit, shared λ,
   bootstrap bands) and the staged go/no-go. The 13-seed gate family. cuML
   full-substrate references per rung up to the VRAM ceiling as the
   non-parametric benchmark. Corpus representativeness audit (MiniLM's
   training mix vs ours; MS MARCO as in-model/out-of-corpus probe).
   [sealed through 25M + P1 analysis; 50M = R0267 in flight; 100M = owner
   decision after the 50M gate]
6. **The distribution story.** Map packs (static files + HTTP range requests:
   density planes, Morton/tile-sorted points, LOD, text sidecars); the
   viewer's layered rendering; in-browser projection (transformers.js MiniLM
   int8 + ONNX map head — ~80 MB total, no server). Storage/bandwidth tables.
   [built, PLAN6]
7. **Limitations & future work.** 2D legibility vs 3D volume (PLAN7,
   teleport interface); frame evolution across model versions (Procrustes
   alignment); corpus coverage gaps from the representativeness audit;
   single-encoder scope (MiniLM-L6-v2 384-dim).
8. **Reproducibility statement.** Everything trained on one consumer GPU;
   GPU-h table per rung; sealed configs + code pointers; the rounds ledger.

**Figures** (each doubles as an interactive in D3): aligned ladder maps
(Procrustes-chained, same frame, 2M→100M); fneg ablation (fog before/after at
matched dose); drift curves with asymptote bands + the gate; instrument
calibration (collapse/fog on planted failures); cuML-vs-parametric same-frame
comparison; viewer + in-browser projection screenshot; GPU-h/cost ladder.

**Claims discipline.** Every number in the paper traces to a sealed result
(resultcheck passes) or is labeled sandbox/descriptive. The incident record
(sampler catch, salvages, re-seals) is summarized honestly — it is part of the
method's credibility, not a liability.

## Paper references (call-outs, with latent-labs lit numbers)

Core method lineage:
- **UMAP** — McInnes, Healy, Melville 2018 [lit 0001]
- **Parametric UMAP** — Sainburg, McInnes, Gentner 2021 [lit 0026]
- **t-SNE** — van der Maaten & Hinton 2008 [lit 0002]
- **LargeVis** — Tang et al. 2016 [lit 0032] (negative-sampling lineage)
- **On UMAP's True Loss** — Damrich & Hamprecht 2021 [lit 0199] (grounds our
  BCE/kernel/negative-sampling treatment; closest theoretical kin to fneg)
- **Heavy-tailed kernels in t-SNE** — Kobak et al. 2019 [lit 0200] (the
  gcauchy tail-exponent arm)
- **PaCMAP** — Wang et al. 2021 [lit 0027] (mid-near pairs; our 4A ablation)
- **TriMap** — Amid & Warmuth 2019 [lit 0028]
- **densMAP** — Narayan, Berger, Cho 2021 [lit 0005] (our 4B density arm)
- **Initialization is critical (global structure)** — Kobak & Linderman 2021
  [lit 0003]
- **Negative sampling origin (SGNS)** — Mikolov et al. 2013 [lit 0056]

Scale / systems:
- **GPU UMAP (cuML)** — Nolet et al. 2021 [lit 0006] (our reference frames)
- **Out-of-core UMAP on GPU** — [lit 0197] (our graph builder method at 50M+)
- **FAISS / billion-scale ANN** — Johnson et al. [lit 0065]
- **openTSNE** — Poličar et al. [lit 0033] (scaling prior art)

Substrate / embeddings:
- **Sentence-BERT** — Reimers & Gurevych 2019 [lit 0058]
- **sentence-transformers scaling** [lit 0069]; **all-MiniLM-L6-v2 model
  card** + **MiniLM distillation** (Wang et al. 2020) — cite both for the
  encoder; the model card's training-mix table is the source for the
  representativeness audit
- Corpora: **FineWeb-Edu** (Penedo et al. 2024), **RedPajama-V2**, **The
  Pile** (Gao et al. 2020) — direct citations, not in lit index
- Audit corpora: **MS MARCO** (Nguyen et al. 2016; non-commercial research
  license — eval probe only), **webis/tldr-17 Reddit** (Völske et al. 2017),
  **GOOAQ** (Khashabi et al. 2021)

Visualization systems & concepts:
- **Nomic Atlas** [lit 0068] (large-map viz prior art)
- **latent-scope** (Feldman) — cite as software; the UI explainer's lineage
- **Procrustes analysis** — Schönemann 1966 (alignment chain)
- Software citations: transformers.js, onnxruntime-web, RAPIDS cuML/cuVS,
  PyTorch — cite per their CITATION files

(Discussion-section candidates, cite if the text earns them: alignment &
uniformity [lit 0137]; glass-box UMAP [lit 0167]; generalizable spectral UMAP
[lit 0172].)

## D1 — README requirements

Top-to-bottom: one-paragraph pitch (the world-map metaphor + a hero image of
the aligned ladder); **Use a trained basemap** (pip/uv install path, load
checkpoint from HF, `transform()` new MiniLM embeddings, 10-line example;
in-browser link); **Explore the maps** (gh-pages demo links); **Train your
own** (data expectations, graph build, the recipe with the four treatment
fields and why, GPU-h expectations table, instruments to watch); **The paper**
(PDF + interactive links, BibTeX); **Repo map** (what's research scaffolding
vs supported surface); license + citation. Keep the rounds/receipts machinery
documented but clearly marked "research protocol, not required to train".

## D2 — gh-pages demo maps

The PLAN6 stack is built; publication needs the queued items: publish-profile
packer (strip round-* provenance to the published subset), GCS bucket + CORS
for deep points (owner's GCS account), gh-pages workflow (viewer is static;
`mapviewer/scripts/deploy.sh` adapts), and a landing page that routes:
maps / concepts / UI guide / paper / repo. Flagship map = the 100M (or 50M
if 100M is pending at publish time), plus the 2M sandbox map for instant load.

## D3–D5 — the moonshine articles (still substrate, one project, three routes)

One still project (`~/.agent/moonshine/basemap-pub/`), three articles sharing
components and the map-pack loaders; deployed into gh-pages.

- **D3 interactive paper**: same text as the PDF (single markdown source →
  pandoc/tectonic for arXiv per the sae-papers pipeline; the still renders the
  same source with figures swapped for interactives — live ladder maps,
  drag-the-band drift explorer, in-browser projection demo embedded).
- **D4 concepts explainer** ("how to build a world map"): the pedagogical
  version — neighbor graphs, attraction/repulsion, why parametric, dose,
  fog + fneg with an interactive before/after, collapse/fog instruments as
  interactive diagnostics. Audience: knows embeddings, hasn't read UMAP
  internals. This is the basemap-plan article's material, rewritten public.
- **D5 UI explainer** ("reading the map"): the viewer's grammar — density vs
  points, LOD, corpus filters, bin previews, text reachback, projection
  panel. Short, screenshot/GIF-driven, doubles as viewer help.

All three follow the moonshine editorial rules (articles-not-dashboards,
anti-slop pass, editing pass). Story-discovery checkpoints with the owner per
the moonshine process before building D3/D4.

## D7 — model publishing

HF repos (owner names them; suggest `enjalot/basemap-minilm-100m` +
`-2m-demo`): checkpoint (.pt), ONNX head, quantization sidecars if int8-path,
model card with recipe, gates passed, instrument readings, corpus mix,
representativeness caveats, license. The card's numbers come from sealed
results only.

## Build order

1. **Now (during R0267):** this plan review → README draft (D1) → paper
   skeleton + section drafts 1–4, 6 (D6) → concepts-article story discovery
   (D4) → publish-profile packer + gh-pages scaffold (D2).
2. **After 50M gate / 100M decision:** experiments section + figures finalize;
   flagship map packed + deployed; model cards (D7).
3. **Then:** interactive paper build (D3), UI explainer against the deployed
   viewer (D5), arXiv PDF pipeline (sae-papers pandoc+tectonic pattern),
   submission.

## Owner decisions needed (not now, but before their build steps)

Title; author list; license (code + models + packs); arXiv category
(cs.LG primary, cs.HC cross?); HF repo names; GCS bucket; whether the
interactive paper is canonical (PDF generated from the same source) — the
sae-papers pipeline supports yes.
