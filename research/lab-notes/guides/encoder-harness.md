# Encoder harness — comparing embedding models on a corpus

The standard battery for evaluating a new embedding encoder as a basemap
substrate. This is the durable version of
`latent-basemap/cards/encoder-harness-checklist.md`, promoted after every
step was validated (mostly the hard way) during the 2026-09-02→04 MONET /
NeoMME / their-UMAP evaluations. Run top-to-bottom; each step guards a
failure that actually happened.

## The battery

1. **Embed with a verified prompt form.** Use the encoder's documented
   query/document template and **assert on the produced token ids** (e.g.
   the doc-prefix token is present), never on the call succeeding.
   *Incident:* HF processors with loose `**kwargs` warn-and-ignore a bad
   prompt kwarg and silently emit plain-text embeddings (NeoMME `<doc>`).

2. **cone_stats before mapping.** L2 norm of the substrate mean over
   unit-normalized rows (per-modality means too, if multimodal). Mean-norm
   **> ~0.3** ⇒ anisotropic cone: mean-center + renormalize, report **both
   raw and centered** numbers. *Validated:* NeoMME text mean-norm 0.84 →
   FFR 0.347 raw vs **0.465 centered** (+34%); the cone explained ~half its
   gap to jina — and the other half was real, which is exactly why both
   numbers must be reported.

3. **Truth graph** (exact kNN, k=15) — and treat any faiss/ANN index as
   **metric-unknown-until-checked** (IP = descending sims, self at col 0;
   L2 = ascending dists). *Incident:* the MONET publisher index was IP;
   L2 assumptions inverted rarity entirely.

4. **Champion 2M map** on the sealed recipe (md000 / dose4 /
   rankneg 25%-of-N / bs16k / pos 0.10 / tanh4) — off-recipe numbers are
   not cross-encoder comparable.

5. **quick_ffr_v2 @0.1%** on the map's own truth (mind the
   training-key-vs-v2 key difference in aggregators).

6. **Cluster spectrum / rare-region fraction** — annotate saturation: any
   coverage-count metric saturates when the draw is a large fraction of
   the pool.

7. **Probe reception**: a fixed held-out probe through the trained head,
   recall@15 — the fair cross-arm/cross-encoder metric (each substrate's
   own truth graph is a differently-difficult exam; FFR deltas overstate
   the cost of density-flattened draws).

8. **Forensics as needed** — dense sinks may be real topic manifolds, not
   junk (reddit gaming/relationships; CA reply-tweets).

## Multimodal addendum (NeoMME exp-2/2b, 2026-09-04)

A joint image+text encoder can embed each modality as an intrinsically
separate sub-manifold. De-coning recovers pair-*retrieval* signal
(matched-pair margin 0.037 → 0.253) and general cross-modal proximity
(first cross-modal neighbor rank 176K → 3.9K), but does **not** merge the
modalities (centered cross-modal frac@k15 ≈ 0.006; own caption still at
median rank ~54K). Four numbers fully characterize a joint space:
cone_stats, centered matched-vs-random margin, first-cross-modal-neighbor
rank, matched-pair rank. A pair-faithful joint basemap requires an
explicit bridge (injected matched-pair edges — exp-2c).

## Reference results (same harness, comparable rows)

| encoder / space | dim | FFR@0.1% (2M champion) |
|---|---|---|
| MONET DINOv2-G/14 | 1536 | **0.826** |
| laion CLIP ViT-L/14 (sisap) | 768 | 0.710 |
| jina-v5-nano (text, fineweb) | 768 | 0.643 |
| MONET CLIP ViT-B/32 | 512 | 0.649 |
| NeoMME-260M text (fineweb) | 1024 | 0.347 raw / 0.465 centered |
| MiniLM-L6 (text, fineweb) | 384 | 0.456 |

Instruments: `center_substrate.py`, `neomme_exp2_analyze.py`
(anisotropy diagnostic), `knobs_2m.quick_ffr_v2`, `image_map_pipeline.py`.
See also `research/markdowns/0138-embedding-anisotropy.md` and the faiss
metric-convention memory.
