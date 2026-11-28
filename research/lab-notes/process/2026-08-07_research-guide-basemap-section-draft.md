# DRAFT — proposed replacement for `guides/research-guide.md` §2

**Status:** DRAFT for owner review, not authority. Written by the autonomous
runner per campaign `basemap-100m/campaign-2026-08-07-u12-diverse-rung.md`
Track Y. The live §2 still describes the pre-July position ("current scaling
experiments go to 1M"), which is roughly two orders of magnitude and one
substrate behind where the program actually is. Companion document:
`2026-08-07_basemap-100m-month-review.md`.

Everything below is intended to be pasted over §2 of `guides/research-guide.md`
if the owner accepts it. Nothing here is a new claim — every number traces to an
accepted review in `basemap-100m/`.

---

## 2. Global Parametric UMAP (Basemaps)

**Goal:** Train a neural network that maps any embedding to a stable 2D
position, creating a reusable "world map" of an embedding model's space.

**Repo:** [latent-basemap](https://github.com/enjalot/latent-basemap)

**Active plan (2026-07-10 →):** [plan-basemap-100m.md](plan-basemap-100m.md).
The numbered protocol in [`basemap-100m/`](../basemap-100m/) is the operational
source of truth: pre-registered rounds, fail-closed checks inside the science
code, receipt-generated results, independent post-hoc review, and budget caps.
Owner-issued `campaign-YYYY-MM-DD-*.md` files set priorities for a bounded
window but are guidance, never launch authority. Preceded by
[plan-basemap-atlas.md](plan-basemap-atlas.md) (completed — its §9 addendum and
Track 1 established that the 1/N recall law is a map-resolution artifact and
that capacity, not compute, is the scale lever).

### 2.1 Current position

- **Substrate is prompted, not raw.** Every current rung embeds under the
  literal `Document: ` convention with the local native-8192 Jina-v5 closure.
  The pivot happened because the raw substrate failed its own probes (R0177
  found 914 exact stored-fp16 control/training memberships in the historical
  FineWeb normalization pool).
- **The scaling question is resolved as an interaction, not a size law.**
  R0207's width × N factorial reads `both-widths-flat-at-low-dose`: at
  0.6781781544098838 positive draws per directed edge the composition-controlled
  ladder is retention-flat at both h2048 and h4096. The earlier "size
  regression" (R0187, Pile FFR) is a **dose × capacity interaction** — at fixed
  h2048 the 1.3743 dose degrades the full rung that the 0.6782 dose does not,
  and h4096 buys only a small Pile-FFR gain **at the same low dose** (`+0.0130`
  full, `+0.0395` half, against R0190's `0.011635` three-seed noise SD) for
  `3.118×` the train wall. R0188/R0189/R0190 showed the regression is
  seed-sensitive (seed 43 no, seed 44 yes), which is why no single-seed size
  claim was ever safe. **No cell tests h4096 at the 1.3743 dose**, so "capacity
  absorbs dose" is untested rather than established — see
  `logs/process/2026-08-07_basemap-100m-month-review.md`.
- **Largest map in flight:** the 12,474,331-row prompted-diverse U12 population
  (English FineWeb/RedPajama/Pile plus 19 languages, Polish held out) at h2048,
  seed 42. Largest *completed* prompted English rung: 7,952,419 rows (R0171
  graph, R0184 dose midpoint).
- **v0 candidate:** `basemap-jina-v5-nano-en-2m-v0` is compiled (R0204) and
  registered locally (R0205) with its limitations attached — 7 of 11 named OOD
  probe failures at the canonical seed 42, 6 of 11 at seed 43. **Hugging Face
  upload is unauthorized and has not occurred; it is an owner action only.**
- **External baselines:** aUMAP stands as the comparison (R0183, historical and
  non-paired at 2M). GrEASE is closed on a *measured* instability finding
  (R0206: 2.0e-3 GrEASE / 2.0e-2 NUMAP against a 1e-4 tolerance under batch
  recomposition). Standing owner instruction: no fifth GrEASE attempt.

### 2.2 Registered gate families

A gate family is only usable against maps it is commensurate with. Two exist,
and a third is required before any diverse-scale quality claim:

| family | round | scope | status |
| --- | --- | --- | --- |
| prompted English 2M, four seeds (42–45) × six metrics | R0160/R0161 | prompted FineWeb English 2M | registered; all 24 cells pass for v0 |
| mixed-English quarter | R0193 | composition-controlled quarter rung | registered |
| **prompted diverse U12** | — | 12.47M diverse population | **does not exist**; needs ≥3 seeds for a mean − 2σ gate |

The six metrics are density-v2, FFR, purity fidelity k256 and k1024, projection
FFR, and held-out recall@10. Density-v2 and projection FFR are **diagnostic**,
transcribed but not decisive.

**The rule that follows:** do not score a diverse map against the English 2M
floors. R0207's design memo states it directly — score by scale-relative
retention against the nearest composition/prompt/width-matched rung, and do not
reuse FineWeb-only absolute floors. Absolute diverse values are transcribed as
descriptive until the diverse seed family exists.

### 2.3 Operating rules

These are registered by evidence, not preference. Changing one needs a round.

1. **Dose rule.** Successful positive-LR updates are derived from the active
   graph, never fixed by hand:
   `updates = ceil(1,000,000 × active_directed_edges / 603,086,368)`, where the
   constants are the accepted R0184 full-rung updates and directed edges. This
   holds the treatment at **0.6781781544098838 positive draws per directed
   edge**.
2. **Draws-per-edge is the dose unit.** Not epochs, not steps, not wall time. A
   rung at a different N with the same draws-per-edge is dose-matched; a rung at
   the same step count is not.
3. **Width: h2048 at the low dose.** At 0.6782 the h4096 Pile-FFR gain is small
   (`+0.0130` full rung) and costs `3.118×` the train wall — `0.00242` marginal
   Pile FFR per extra GPU-hour. h4096 is not selected. This says nothing about
   h4096 at a higher dose; that cell has never been run.
4. **No cross-checkout object restore in science cells** (the R0200 lesson).
   dill/pickle checkpoints that resolve code from a foreign or mutable checkout
   are banned as science inputs; restore via explicit state dicts inside the
   round's authenticated release, or retrain inside the round.
5. **Identity discipline for held-out data** (the R0178 lesson, extended by
   R0208). Judge leakage by more than one identity — stored-fp16 row bytes
   against the training matrix, stored-fp16 repeats within the probe set, and
   exact source-row membership — and report disagreement rather than hiding it.
   Stored-vector equality alone is not sufficient evidence of text identity.
6. **Sharded fp32 graph execution.** Above single-GPU capacity, train one shared
   fp32 IVF coarse quantizer, clone it into row-disjoint ≤4M-row shards, search
   every shard at the same nprobe, and take the exact global top-k by similarity
   descending then global ID ascending. A shard that holds no vector in a
   query's probed lists contributes nothing and must be excluded from the merge,
   not ranked (the R0209 lesson on language-blocked populations).
7. **Scale-relative before absolute.** Every cross-scale claim is a ratio against
   a commensurate reference. Absolute floors travel only within the population
   family that calibrated them.

### 2.4 Core research questions (open)

- **The diverse seed family.** Seeds 43/44/45 of the U12 treatment with
  byte-exact graph reuse. Until it exists the 12.47M rung has a retention
  readout but no qualification, and no atlas-quality or production claim is
  available at diverse scale.
- **OOD universality.** Are the 7-of-11 named probe failures a property of the
  2M English map, of the prompted substrate, or of the probe construction? The
  repaired multilingual reserve (R0208, `jina-prompted-u12-ood-probe-pack-v2`,
  999,880 rows, exactly training-disjoint under three identities) makes the
  multilingual half of this testable for the first time.
- **The dose floor.** Flatness is measured at 0.6782 and degradation at 1.3743
  for h2048. Nothing has probed *below* 0.6782, so the cheap end of the dose
  axis is unmeasured — and it is where the remaining cost savings would come
  from.
- **Publication decision for v0.** Registered locally with honest flags; whether
  it ships to Hugging Face is an owner call.
- **Representativeness at the target scale.** The original question — how much
  data is needed to faithfully represent the full space — is still open, but it
  is now answerable in the dose × capacity frame rather than as a row count.

### 2.5 Integration with Latent Scope

[latent-scope#81](https://github.com/enjalot/latent-scope/issues/81) — Global
UMAPs in Latent Scope.

The vision is unchanged: selecting an embedding model optionally loads a
pretrained basemap, and the user's data projects onto the global map instead of
getting its own UMAP. What has changed is the honesty requirement — any basemap
shipped for this purpose must carry its OOD limitations with it, because v0's
own probes say that a map trained on English FineWeb does not place every
domain well.

**Requirements:**
- Basemap model published to HuggingFace (save/load pattern like latent-sae)
- Latent Scope loads basemap and runs inference (forward pass through MLP)
- UI shows the global map with the user's data highlighted
- Option to still run per-dataset UMAP for local structure
- **Ship the limitation table with the model card, not separately**
