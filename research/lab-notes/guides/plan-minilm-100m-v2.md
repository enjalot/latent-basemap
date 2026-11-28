# Plan: MiniLM 100M v2 — the atlas rebuilt with everything we learned

**Status:** ACTIVE (owner-directed 2026-08-07, run autonomously). Supersedes
`basemap-100m/campaign-2026-08-07-u12-diverse-rung.md`, which closed with
R0208–R0214. Written 2026-08-07; §Why item 2 and Phase 0-F corrected
2026-08-08 against accepted R0215.

**Corpus confirmed by owner 2026-08-08:** FineWeb-edu 40M / RedPajama 25M /
Pile 25M / code 10M = 100M. Common Corpus is held **entirely out** as OOD
probes, so no CC training mass and no disjointness audit against it. Code
comes from `bigcode/starcoderdata` — The Stack v2 stores only Software
Heritage blob pointers with no inline text and is unusable without an S3
content pipeline; starcoderdata is the curated, quality-filtered,
permissive-by-construction alternative, chosen over `the-stack-dedup`
because its filters remove exactly the degenerate near-duplicate content
that R0215 showed produces edgeless rows.

## Why

1. **Product:** all-MiniLM-L6-v2 is the most widely deployed sentence encoder;
   a high-quality 100M basemap makes the universal-projector offer real —
   anyone with a MiniLM-embedded corpus can project into a stable atlas.
2. **The v1 150M map is visibly broken and we now know why — measured, not
   assumed (R0215, accepted 2026-08-08).** Its graph (`edges_150m_k15.npz`)
   came from the Modal-era PQ48x8 index, with uniform weights, trained before
   the duplicate policy, dose rule, and gate calibration existed.

   R0215 measured the damage against exact neighbours and **corrected this
   section's original wording**:

   - **The graph is globally wrong, not locally defective.** Edge precision is
     `~0.47` in *every* population, including a density-matched control drawn
     from ordinary map interior (`0.4816`). Under half of each row's true
     nearest neighbours are recovered anywhere on the map. This is stronger
     than the original premise and is the core justification for never reusing
     a PQ-derived topology.
   - **Filaments are a graph artifact: confirmed.** Filament rows score
     `0.4275` against the `0.4816` control — a `0.0541` gap against a
     pre-registered `0.02` threshold.
   - **"Uncontrolled duplicate mass" as the clump explanation: REFUTED.**
     Duplicate-family membership in clump cores is `0.0360` against `0.0305`
     in the control — a `0.0055` gap, inside the registered threshold for *no
     separation*. Clumps are **not** duplicate-dominated and this plan should
     not claim they are.
   - **What clumps actually are: an edge-absence artifact.** Clump rows carry
     **twice** the canonical degree-zero rate (`0.0365` vs `0.0180`), and the
     degree-zero rows are exactly the excluded rows. A row with no valid
     canonical edges gets no attractive force and piles up wherever
     initialization leaves it. R0034 recorded `2,779,481` such rows (~1.85%)
     map-wide; R0215 located where they concentrate.

   **Consequence for the rebuild:** the fix is *not* "deduplicate harder". It
   is (a) an exact graph at every rung, and (b) a guarantee that every retained
   row keeps valid edges after canonicalization — a degree-zero tripwire on
   each graph build, which no prior round had.
3. **The data is local:** 405M MiniLM-120 vectors (FineWeb 99 / RPJ 150 /
   Pile 177 shards). No large embedding program needed; diversity additions
   are cheap (MiniLM embeds ~20M chunks in well under 1 GPU-h; chunking is
   the work).

## Phase 0 — forensics + corpus design (mostly CPU, ~1 GPU-h)

- **F. v1 artifact forensic — DONE (R0215, accepted 2026-08-08, 0.08 GPU-h).**
  Sealed as `minilm-v1-150m-map-forensic-v1`. Selector: `1536²` heatmap bins,
  clumps = components of the `≥p99.9` mask, filaments = `≥3×`-background
  corridors between clump centroids, plus a **density-matched field control**.
  One prediction confirmed, one refuted, and one mechanism found that was not
  predicted — see §Why item 2. The degree-zero finding adds a required
  tripwire to every Phase 2 graph build.
- **C. Corpus design — CONFIRMED by owner 2026-08-08** (supersedes this
  section's original proposal of Pile 20M / code 7.5M / CC 7.5M):

  | corpus | rows | state |
  | --- | ---: | --- |
  | FineWeb-edu | 40M | MiniLM-120 embeddings already local |
  | RedPajama | 25M | already local |
  | Pile | 25M | already local |
  | `bigcode/starcoderdata` code | 10M | chunk + embed (in progress 2026-08-08) |
  | **total** | **100M** | |

  Common Corpus contributes **no training mass** and is held entirely as OOD
  probes. That removes the R0173/R0178 disjointness audit for CC — the probes
  cannot be contaminated by a corpus we never train on — and preserves the
  strongest universality probes we have (Cebuano, Danish, Latin are far from
  English-centric MiniLM precisely because it never saw them).
  Keep held-out reserves per training corpus for eval.
- **D. Duplicate census** at the new-corpus level (R0033 machinery):
  representative universe with multiplicity metadata. **Re-scoped by R0215:**
  the census is still needed to build the representative universe, but its
  justification is no longer "duplicates cause the clumps" — that was
  refuted. Its real job is to feed the degree-zero tripwire, since exclusion
  is what strips a row's edges.

## Phase 1 — calibration at small N (~3–4 GPU-h)

- 2M mixed-MiniLM family (same composition shares as the 100M target),
  fresh exact k15 fuzzy graph, h2048, low dose (0.6782 draws/edge), seeds
  42/43/44/45 (~0.25 GPU-h per seed at MiniLM edge counts) → register the
  commensurate gate family (mean − 2σ, the R0161/R0193 method).
- One high-dose cell as a dose×capacity check on this substrate (the jina
  interaction predicts high dose hurts at large N — verify direction cheaply
  here, and never run high dose at big rungs).

## Addendum 2026-08-07 — lit 0197 (out-of-core GPU UMAP, MLSys 2026)

`research/markdowns/0197-out-of-core-umap-gpu.md` (cuVS/cuML, NVIDIA) changes
Phase 2 economics and adds eval anchors:

- **Graph builder candidate:** cuVS out-of-core all-neighbors (balanced
  k-means + spilling, per-cluster local graphs, merge kernel) built an
  87.6M×768 graph in 273 s on 8×H100 and is tunable to one 32 GB 5090 via
  (c, s). Add a Phase-1 qualification round: build the 2M and one 8M graph
  with cuVS in the local cuml-env, score sampled exact recall against our
  ≥0.90 floors, and compare wall-clock vs the R0171 sharded-fp32 path. If it
  qualifies, Phase 2 graph costs drop by roughly an order of magnitude; our
  fuzzy-weight stage consumes its kNN output unchanged. Their Appendix A
  (IVF-PQ needs 96 subquantizers + exact rerank and is still 3.5–19.8×
  slower at matched recall) independently confirms the v1-150M PQ-graph
  diagnosis.
- **Full-scale teacher:** out-of-core cuML UMAP makes a non-parametric
  teacher/ceiling embedding feasible at 25M and 100M on GSV — replace the
  ≤4M-extrapolated ceilings with measured ones at the target scale.
- **Eval parity:** add Monte-Carlo subsampled trustworthiness (their
  protocol) to panel-v2 so our maps are directly comparable to the cuML
  line's published numbers; adopt their MiniLM-embedded Amazon Reviews sets
  (Beauty/Appliances/Food) as external probes (see
  `research/benchmarks.md` §3).

## Phase 2 — composition-controlled nested ladder to 100M (~45–60 GPU-h)

Nested, composition-fixed, one variable per rung (the R0187 design):
**6.25M → 12.5M → 25M → 50M → 100M**, all h2048, low dose, seed 42, exact
sharded-fp32 GPU graphs with ≥0.90 recall qualification (R0171 path; the
120M-graph-in-~8h MiniLM precedent bounds graph cost), bf16, host-int8
residency for the biggest rungs (38 GB for 100M×384 int8 — fits the 123 GB
host), updates derived from sealed edge counts (100M ≈ 4.1M updates ≈ 10.3 h
at ~110 upd/s — split queues or raise the per-queue cap by owner note).
Retention gates per step (0.97 floors); per-corpus FFR slices including the
new code slice; density-v2 transcribed everywhere; render tripwires; and a
**degree-zero tripwire** on every graph build (R0215).
Reserve seed replays for boundary/discordant outcomes only. If a step
regresses: one targeted h4096 sibling at the failing boundary (the R0191
playbook) before any recipe change.

## Phase 3 — the atlas artifact (~8–12 GPU-h)

- **The Phase 3 gate is `MAD_n` at n = 29 on the 2M universe — owner ruling,
  2026-08-11.** Train **13 new 2M seeds** under the **unchanged R0217
  treatment**, pool them with the existing 16 on the **frozen panel**, and
  re-fit the calibrated `MAD_n` floors at **n = 29** per R0234's calibration
  method, **publishing attainability and detection power beside the floors**.
  ~0.25 GPU-h per seed ≈ 3.25 GPU-h.
  - **The family is 2M-only. Rung maps are judged by this gate and are never
    added to its family.** A gate whose family grows to include the maps it
    judges is not a test — that is precisely the v0 wrong pass, where
    R0195/R0204 qualified on R0161's own fitting cells.
  - **The `c8-seed42` coupling resolves however the n = 29 fit lands. Do not
    tune anything to preserve the published pass.** Review-0250 showed that
    reproduction was estimator-contingent; if the n = 29 fit fails that cell,
    that is the answer and it is published as the answer.
  - This supersedes the "3–4 seeds" this line specified until 2026-08-11 and
    the interim "n ≥ 16". At n = 4 the identity `max|z| ≤ (n−1)/√n = 1.5`
    makes a `k = 2.0` floor unfalsifiable on its own cells, so the original
    line would have produced another qualification that could not fail. See
    "Rules earned" below and `../basemap-100m/AUDIT-r0161-r0193-old-floors.md`.
- **Purity's role at 100M is settled in this pre-registration, not at trip N (owner,
  2026-08-17).** Purity is a family-calibrated, lineage-bound metric: it is only gateable at a
  rung whose substrate contains the R0216-c3 2M prefix R0218's frozen reference was fit on.
  **Before the 100M train, verify whether the sealed 100M substrate's lineage contains that
  2M prefix.** If it does not — the expected case, since the 100M substrate shares the R0237
  ladder lineage (whose first-2M rows are `cdb11377…`, not R0218's `cb44d0a7…`) — then this
  pre-registration must state purity's 100M role up front as **DESCRIPTIVE** (scored against a
  100M-prefix inline reference + centroids, labelled with the same lineage caveat), exactly as
  R0267's 50M rung had to (see `../basemap-100m/plan-50m-stage-2026-08-15.md` "Amendment —
  purity is DESCRIPTIVE-only at 50M"). The gated Phase-3 family metrics stay collapse / fog /
  held-out FFR unless a 2M-rooted ladder (the standing rule above) restores gateable purity.
- 2 seeds at 100M for stability numbers (Procrustes/anchor-overlap). Two seeds
  is fine *here* because these are descriptive stability numbers, not a gate;
  do not let a gate be fitted on them.
- Full OOD universality panel (the probe sets are MiniLM-native already) +
  TwoNN confidence predictor per probe.
- Registry entry: **do not copy the R0205 v0 pattern.** R0205 registered the v0
  map on R0195/R0204's "all four seeds pass all six gates", where those four
  seeds *are* R0161's fitting cells — a pass that was arithmetically guaranteed.
  The registry entry for this atlas must cite gate evidence from cells the gate
  was **not** fitted on, and name them.
- Map viewer tiles; HF publication decision stays a manual owner action.

## Phase 4 — the projector product (CPU + <1 GPU-h)

ONNX export + inference-cost characterization (the never-done review item),
a projection-confidence score from the TwoNN predictor, and a "project your
corpus" demo path through latent-scope (#81). This is what makes the popular
substrate worth it.

## Corpus loading contract (established R0025, re-confirmed 2026-08-08)

The 100M universe mixes **two shard formats**, and assuming either one silently
corrupts row provenance. Any assembler must detect per shard:

- **The three base MiniLM-120 corpora** (fineweb-edu 99 / RedPajama 150 /
  pile 177 shards) are `raw-headerless-float32-little-endian-with-.npy-suffix`
  — despite the extension there is no NumPy header, and `np.load` fails with a
  misleading "contains pickled (object) data". Read with
  `np.memmap(path, dtype='<f4', shape=(filesize // 1536, 384))`.
- **The new starcoderdata code corpus** is a real `.npy` written by `np.save`
  (self-describing; keep it that way).

`row_policy` is R0025's: **complete 384-float32 rows only**.
`trailing_fragment_policy` is R0025's: **ignore an incomplete non-row trailing
fragment, but bind the full source file SHA-256**. Exactly one such fragment
exists — `fineweb .../data-00037-of-00099.npy`, 802 trailing bytes over
`912,356` complete rows. Every other shard divides evenly. Truncating to whole
rows is the accepted, already-reviewed treatment; *offsetting* past the fragment
would shift every subsequent row id.

Verified availability 2026-08-08: fineweb `93,880,716` / RedPajama `84,053,342`
/ pile `227,613,720` / starcoderdata code `10,000,000` = **413.5M**, all four
above their 40/25/25/10 targets.

## What carries over (the lessons ledger)

Exact graphs ≥0.9 recall (never PQ topology again) · fuzzy weights + binary
targets · representative-only universes, multiplicity as metadata · low dose
0.6782 draws/edge, dose registered not update counts · h2048 default, width
only as targeted boundary probe · seed-calibrated mean−2σ gates per universe,
never cross-universe floors · composition-fixed nested ladders · disjoint
audited OOD reserves · bf16 ≥30M · host-int8 residency · eval-input
authentication before trains · CPU smoke · no cross-checkout restores ·
memory bounds cited from measured rounds · density-v2 transcribed always ·
detect shard format per file, never assume · degree-zero tripwire on every
graph build (R0215).

## Rules earned in Phase 1 — apply these at every Phase 2 rung

Each of these cost a failed queue or a review downgrade to learn. They are
cheap to apply and expensive to rediscover at 100M.

- **Selection must span the corpus, never prefix it.** An oversample-then-stop-
  at-quota loop silently sampled only the leading 90–94% of each corpus
  (R0216). Sample uniformly over all rows and replace rejected rows with fresh
  draws from the unpicked complement. **Assert shard coverage ≥ 99.9% per corpus
  and abort otherwise** — the assertion matters more than the fix, because the
  defect is invisible in the output.
- **Exclude `fineweb …/data-00037-of-00099.npy` everywhere.** It is damaged, not
  merely ragged: 24.89% exactly-zero rows against 0.00% in both neighbours,
  rising to 55.42% in its tail. Its ~227,000 zero rows are ~97% of all zero rows
  R0033 found across the 150M population. This applies to the 40M fineweb share
  of the ladder.
- **The dose lattice.** The horizon rule is a `ceil`, so achieved draws-per-edge
  can only land on multiples of `409 / active_directed_edges`. That step widens
  as rungs shrink — the 6.25M rung is coarser than the 2M one. Do **not** carry a
  fixed relative tolerance down the ladder. Register instead: the horizon equals
  the exact `ceil` (zero freedom). Note that a second clause bounding
  `|achieved − target|` by one quantum is a *theorem* of the first, not an
  independent guard (Review 0217) — do not present it as one.
- **An in-node recall probe that shares the builder's accumulator is not
  independent** (Review 0216-01). Exactness claims need a separate pass, ideally
  a plain CPU one, computed by someone other than the builder.
- **Do not rewrite a result after a review has bound it.** result-0216 was
  overwritten in place twice, stranding a review on bytes that exist nowhere
  (Review 0217). Append a dated correction instead.
- **Keep rounds narrow.** R0216 bundled substrate assembly with graph
  construction, so a corrupt-shard discovery dragged the graph build through
  four queues and crossed the preparation-wall bound twice. At 100M that
  coupling is far more expensive — split assembly, graph, and train.
- **`latent-labs` must be clean or the reviewer refuses to run**, and a review
  left untracked blocks the *next* review. See `logs/topics/infra.md`.
- **A mean−2σ gate needs n ≫ 4 — now measured, not just argued (R0221/R0222).**
  The 2M family was extended to seeds 42–49 and re-gated at n = 8. At n = 8 the
  identity bound `(n−1)/√n = 2.4749` exceeds the multiplier, and one defining
  cell (seed 48) **failed** its own `purity_fidelity_k256` floor — `7/8` clearing,
  an outcome arithmetically impossible at n = 4. Leave-one-out floor ranges fell
  `1.5–3.7×` versus n = 4, and no floor any longer moves by more than its own
  2σ band when a cell is dropped. Registered floors on this universe are now
  `density_v2 ≥ 0.4335282413076137`, `ffr ≥ 0.3157181021069332`,
  `purity_fidelity_k256 ≥ 0.9660625420699066`,
  `purity_fidelity_k1024 ≥ 0.6737066290217798`, all at **n = 8**
  (`capability:minilm-mixed-2m-quality-gates-n8-v1`, registered and contingent on
  an accepted review-0221). Cost: `0.79 + 0.005` GPU-h. Do this at every rung
  that registers a gate.
- **cuVS nn-descent cannot build the 100M graph on this card, and the binding
  constraint is device memory alone.** The measured RMM floor is `1,048 B/row`,
  which is **97.6 GiB at 100M against a 31.4 GiB card** — a conclusion that
  needs no fit and no extrapolation (Review 0224). The *host* axis is fine:
  100M needs `49.9 GiB` of anonymous memory against 123.4 available, so R0224's
  "both budgets bind" was an artifact of projecting `VmHWM`, which counts clean
  page cache. Phase 2's top rung needs a **batched or out-of-core builder**.
- **Two graph builders reach 100M inside the card, and the constraint is now
  wall, not memory (R0226, qualification only — contingent on an accepted
  review-0226).** Both hold their device footprint at a *fixed shard/cluster
  capacity* rather than at `N`, so neither extrapolates. `sharded-ivf-flat`
  (the R0171 path this plan already specified) is a measured plateau —
  `6.0996 GiB` at 100M, `25.2704 GiB` of headroom, whole-ladder spread `0.80%`
  over an 8x range of N. `cluster-spill-nnd` (paper 0197's out-of-core design
  implemented by hand, since cuVS 25.02.01 ships no `all_neighbors`) plateaus at
  `6.3555 GiB` / `25.0145 GiB` headroom once cluster capacity binds. Measured
  recall at 2M against R0220's sealed exact truth: `0.9708` tie-aware for
  cluster-spill, `0.9461` for sharded-IVF, both clearing the `>= 0.90` floor,
  **zero degree-zero rows at every rung for both**. Walls at 16M: `239.2 s`
  against `2531.6 s`. Do **not** treat this as adoption, and do not assume
  cluster-spill's recall holds above 2M — its cluster count goes from 8 at 2M to
  200 at 100M, and there is no exact truth above 2M to check it against.
- **Guard host memory on ANONYMOUS bytes, never RSS — now measured twice.**
  R0226's 16M cluster-spill cell held `56.96 GB` of RSS against `3.43 GB`
  anonymous: 94% clean file-backed page cache, evicted rather than swapped.
  R0224's guard, which charged RSS, would have refused a cell using `3.2 GiB` of
  swappable memory. Judge swap as growth over a pre-launch baseline, never as an
  absolute level.
- **The igd memory law is quantised, not linear:** `2 B/row × roundUp32(1.3 ×
  igd)`, fitting five measured points to ≤1.4%. igd 64 and 65 cost the same to
  40 KB; 48→64 costs what 65→96 costs; 96→128 doubles. Do not fit a linear
  bytes-per-row-igd rate — R0224's `3.20 B/row-igd` was a two-point artifact its
  own third point contradicted.
- **Hand cuVS a read-only memmap, never an anonymous array — this is a safety
  precondition, not an optimisation, and it must be asserted in the round
  contract.** Both GPU wedges in this program were NVIDIA UVM page-fault
  deadlocks on driver `570.211.01`. R0224 stuck at `uvm_va_space_mm_shutdown`
  after a 16M materialise reached 46.7 GB RSS and exhausted swap; R0232 stuck at
  `uvm_parent_gpu_replayable_faults_isr_lock` with device memory at baseline and
  **no signal ever sent** — the only delta was an anonymous `ndarray` instead of
  a memmap. cuVS allocates through managed memory, so the GPU takes replayable
  faults against whatever host buffer it is given: file-backed pages map
  cheaply, anonymous pages force fault-driven migration. The rule applies to
  **every** buffer, including intermediate ones a streaming builder assembles —
  R0232 was commissioned without that clause and wedged the box.
## Binding before any ladder map is trained (owner directive, 2026-08-10)

These gate the *next* phase — training the ladder's maps — and none of them is
optional.

- **Do NOT judge any rung with the n = 13 gate.** It detects a 2σ regression only
  **~17–21%** of the time. **n ≥ 16 is the standing minimum; ~29 is needed for
  real power.** A rung judged at n = 13 is being waved through, not tested.
- **Maps must clear the JOINT criteria** — R0234's calibrated floors *and* the
  retained R0225/R0231 ones. A later registration does not silently supersede an
  earlier released floor; R0231 did exactly that to R0228's `c8-seed42` ffr
  failure and it is why the joint rule exists.
- **`density_v2` stays descriptive-only.** One anchor of 4,000 (row `1449227`,
  1,377 duplicate coordinates, `r_hd == 0`) supplies ~two-thirds of its value;
  dropping it leaves cell ranking correlated at Pearson −0.047.
- **The R0161/R0193 audit must land before any old floor judges a new map.**
  Their identity bounds are `1.5` and `1.1547`, both below 2.0, so **neither has
  ever been able to fail its own cells**, and their measured false-alarm floors
  are **8.6–11.3%**. Capabilities already released under them are affected.
- **Establish the cooperative-stop drill before the first multi-hour training
  node.** A 100M train is ~10 h and until 2026-08-09 there was no safe way to
  stop one. Rehearse it: write `<queue_root>/logs/<node>.abort`, confirm the node
  observes it within minutes (not the 2h52m R0240 took), verify no signal was
  delivered and the card is clean. Never Ctrl-C, `ws kill`, `tmux kill-session`
  or `kill -9`.
- **Do not treat `check_signal_safety.py` (v1) as a gate.** It is unreleased and
  has a known waiver hole — a local `argv = [CUML_LAUNCHER, script]` hoist flips
  a real cuML call to `gpu=False`, waivable with the gate green — and 2 of 18
  planted evasions still evade it. Run it for information; never cite exit 0 as
  evidence of signal safety.

- **The 100M rung's GPU cap is 12.0 h (owner-raised 2026-08-10, from 9.0; and
  from 6.0 before that).** R0240 spent `10.675 h` — ladder `5.581` (succeeded,
  graph built) plus qualify `5.094` (aborted cooperatively at the soft
  deadline) — and reported the `+1.675 h` breach rather than trimming a check.
  The overrun has a named cause: the 51-pass model predicted the *build* wall to
  **1.44%**, but it has **no term for the gatherer**, and qualification's
  neighbour gather runs at **2.2–8.3× read amplification** (3.27 GB/s sequential
  → 60–160 MB/s useful) with page cache serving only **11.6%**. Price a gather
  term separately from passes at every future rung.
- **The 100M rung's GPU cap was 9.0 h (owner-raised 2026-08-10, from 6.0).**
  R0238 assembled, nested and priced the rung but its build was **refused a
  priori** by the wall guard: the non-read term (`9,983.12 s`) fits, and the
  **read** term (`8,254.17 s`) tips it. That refusal was correct and is why the
  round closed at 2.20 GPU-h instead of breaching. The rung needs **~7.04 GPU-h
  clean**, and the 6.0 h figure was set from rungs whose substrate stayed
  page-resident — at 100M it cannot, so the 51-pass I/O term measures
  **1.61–2.29 h against a predicted 0.67–0.92 h** (Review 0238). The cap moved
  because the estimate was wrong, not because the measurement was inconvenient.
- **Never wrap a GPU child in `subprocess.run(..., timeout=N)` — it is a hidden
  `SIGKILL`.** CPython implements that timeout as `Popen.kill()`, so the
  construct silently does the one thing this program has twice needed a reboot
  to recover from. It **fired** on R0238's imbalance grid against a live cuML
  child (Review 0238); the box survived by luck, and the round's "no signal
  delivered to any process" was false. The `check_undefined_names.py` AST guard
  structurally cannot see it. The same construct sits in
  `round0233_nodes.py:978`, `round0235_nodes.py:845` and
  `round0236_nodes.py:1123`, so **every rung of the ladder has run one timeout
  away from a wedge.** Use `Popen` with a polled cooperative flag and let the
  child unwind its own CUDA context; if a hard bound is unavoidable, bound the
  *work* rather than the wall. Purge the construct before any further GPU round,
  and assert its absence in the round contract — a grep, since the AST guard is
  blind to it.
- **Do not signal a process mid-cuVS-build at all — not even `SIGTERM`.** R0232's
  deadlock is located in the **signal-triggered exit path** (Review 0232, from
  the kernel log, alongside an undisclosed **Xid 31 MMU fault**), so the
  cooperative termination the previous rule recommended was itself sufficient to
  wedge the card. "Never SIGKILL" is necessary but not sufficient. Abort in-band
  instead: have the build poll a cooperative flag and unwind its own CUDA
  context, and size cells so they finish rather than needing to be stopped.
  Attaching `py-spy` (ptrace) to such a process is the same hazard.
- **Guard on anonymous memory, not RSS.** At the 6.25M rung the build's host
  anonymous footprint was `7.93 GB` while its RSS read `41.1 GB` — 5× larger,
  because RSS counts the memmapped page cache we deliberately want. An
  RSS-based guard would have refused a cell that was never near memory pressure
  (R0233). Predict and gate on anon; report RSS separately.
- **Disk is not a constraint on the ladder; `/data` fragmentation is.** Peak
  spill scratch is bounded structurally by `pack_clusters_into_groups`, which
  deletes each cluster file after merge — measured at `1536 B` per resident
  spilled row, giving a **true 100M peak of ≤ 25.8 GB**, so Review 0229's
  1.23 TB requirement is withdrawn and nothing needs reclaiming. What *does*
  bite is layout: `/data` cold read measures `5.9 GB/s` on a 4-extent file
  against `1.24 GB/s` on a 395-extent one, which moves the 100M I/O term from
  ~0.6 h to **~2.0–2.3 h** (Review 0232). Budget graph walls from the fragmented
  rate, and prefer writing rung artifacts as few large extents.
- **The maps rule is PRESENCE, not a count.** Two observers of the same process
  reported 10 and 36 matches, because line counts depend on the pattern set and
  on how many segments each library maps (`r--p`, `r-xp`, `rw-p` are separate
  lines). Any non-zero match means do not signal; the number carries no meaning.
  Use exactly this and treat a non-empty result as disqualifying:
  `grep -oiE '/[^ ]*(libcuda|libcuvs|libcudart|libcublas|libcudnn|nvidia)[^ ]*' /proc/<pid>/maps | sort -u`
  Check the **python child**, not its bash wrapper — a wrapper shows zero while
  its child holds the context.
- **`CUDA_VISIBLE_DEVICES=""` does not make a process safe to signal — check
  `/proc/<pid>/maps`.** A reviewer wanting to restart a stuck test run checked
  first and found `grep -cE "libcuda|libcuvs|libcudart" /proc/<pid>/maps` → **10**
  on a process launched with `CUDA_VISIBLE_DEVICES=""` while the card read
  `2 MiB / 0%` (2026-08-11). It declined to signal and waited the process out
  instead. Several rounds have asserted "no CUDA context" from the environment
  variable alone; that is not evidence. Before any signal, grep the maps — and
  if the libraries are there, do not signal, whatever `nvidia-smi` says.
- **Never probe a wedged GPU.** A diagnostic allocation against a stuck UVM lock
  does not fail — it joins the deadlock, adding a second unkillable process
  holding more device memory (2026-08-09). Read `nvidia-smi` and
  `ps -eL -o stat=,wchan:34=` (threads, not processes — a plain `ps -eo stat=`
  misses the stuck thread entirely), then reboot.
- **Hand cuVS a memmap, never a resident array.** At matched N = 2M, non-RMM
  device use is `3.38 GiB` materialize against `0.63 GiB` memmap — the
  difference is 96% of the dataset, which cuVS copies to device outside RMM only
  when handed a resident array (Review 0224). The 100M substrate must be
  memmapped anyway at 153.6 GB against 123 GiB RAM, so the constraint and the
  optimisation coincide.
- **Charge a failed attempt's GPU time to the round.** R0224's first attempt —
  the one that wedged the machine — held the GPU for `1.30235 GPU-h` and was
  reported nowhere, making a round that spent 56% of its cap read as 4.0%
  (Review 0224). R0223 had the same defect in miniature with an unaccounted
  17-second dry run. Reconcile every attempt receipt, including attempts that
  produced no result.
- **A defining cell cannot fail its own floor while `k > (n−1)/√n`.** This
  identity — not the choice of multiplier — is what made every gate in this
  program's history unfalsifiable by its own family. It bounds `max|z|` at
  `(n−1)/√n`, which is `1.5` at n = 4, `2.4749` at n = 8, and first exceeds
  `2` only at **n = 6**. So R0219's "4/4 pass" *and* R0225's "0 failures at
  n = 8 under k = 3.187" are both theorems, and R0161 (n = 4) and R0193 (n = 3)
  could never have reported a failure either (Review 0225). At `k = 3.187` the
  family only becomes able to falsify itself around **n ≥ 13**. Either register
  from that many seeds, or state explicitly that the defining family cannot
  test the floor and rely on held-out cells — R0225's gate was informed by
  exactly three cells, all of them cuVS.
- **Unfalsifiable on its own cells ≠ powerless on held-out cells.** The identity
  constrains only the cells a floor was fitted on, and the 2026-08-11 audit
  measured what that leaves: R0161's floors have **55.20%** analytic power at
  −2σ and genuinely failed three held-out 8M maps at |z| `5.53–9.93`, correctly
  blocking R0171 and R0180. Retiring a floor *because* it is vacuous on its
  defining family would throw away a working instrument. Ask the second question
  every time: does it discriminate on cells it did not fit?
- **The identity already cost this program a shipped qualification.** R0195 and
  R0204 qualified the v0 release on "all four seeds pass all six gates" — and
  those four seeds *are* R0161's fitting cells, so the pass was guaranteed
  before any map existed. R0205 then registered the map on it, and no review
  caught it. This is why the check is "which cells was this floor fitted on",
  asked of every qualification, not a one-time audit.
- **Compound the false-alarm rate across the panel before trusting it.** The
  per-metric rates are `8.5793%` (R0161) and `11.2702%` (R0193), which sound
  tolerable. Six metrics judging one map together give a family-wise
  `41.62%`/`51.20%` independent, `~28–46%` at realistic correlation. A panel
  gate is not its per-metric rate.
- **A projection across one doubling was wrong by 1.94x — measure at the rung.**
  R0251 projected one `sha256` over a 100M substrate at `65.032` s = `25.9x` the
  `2.5109531834854018` s ceiling, from a warm `3.07` GB measurement, and labelled
  the direction of error correctly. R0252 wrote and hashed a real
  `153,600,000,000`-byte file and measured `126.090` s = **`50.216x`**. This is
  the ninth time a quantity moved adversely across a doubling. A 143 GiB file
  costs ~2 minutes to write and ~2 minutes to hash on this box: at that price,
  measure the rung.

  **Corrected 2026-08-11 (review-0252-01 §C, carried by R0253).** The earlier
  wording here — *"the whole discrepancy is cold-cache read rate (`1.218` GB/s
  against the warm `2.362` GB/s)"* — was wrong twice. It is a **tautology**: on a
  fixed byte count the ratio of two times *is* the ratio of two throughputs, so
  observing it explains nothing. And its mechanism is wrong: on this box `sha256`
  alone runs at **`2.80` GB/s** while cold sequential read delivers `2.7–4.8`
  GB/s and warm `11.5` GB/s, so **the hash is compute-bound, not storage-bound**
  — R0251's "warm" `2.362` GB/s was already below the pure-`sha256` rate, which
  is the tell. The durable rule is: **one `sha256` cannot beat `2.80` GB/s here
  whatever the cache does, so `153.6` GB costs `≥ 55` s of pure compute before a
  byte of IO is charged.** The residual is **unexplained and adverse**: the top
  rung managed `1.218` GB/s against the 3 GB rung's `1.523` GB/s, ~`20%` worse
  across the ladder, and nothing in R0251, R0252 or R0253 accounts for it. Do not
  re-assert the cold-cache story.
- **Chunk-poll every long loop; the guarantee does not weaken.**
  `basemap/artifact_identity.py` and `basemap/panel_v2.py` now carry a
  module-level `abort_poll` (None by default) read between existing chunks and
  phases. The 100M hash falls from `50.216x` to `0.026x` the ceiling and the
  per-chunk **median** is flat across a `50x` size span — `1.0277x` spread.
  **Narrowed 2026-08-11 (review-0252-01 §D):** that flatness is a statement about
  the median only. Across the same `50x` span R0252's own sealed `p99` rises
  **`8.45x`** (`0.00478` → `0.04034` s) and its mean `1.54x`. The per-chunk cost
  distribution genuinely thickens with file size; a maximum-over-`m` argument
  explains a rising *maximum*, not a rising *quantile*. Never state
  size-independence without saying which statistic. Every byte is still read in
  order into the same `hashlib.sha256`, the `O_NOFOLLOW` open and the
  before/after `fstat` comparison are untouched, and no digest is ever cached —
  the only new outcome is an exception and **no** digest. Do **not** cache a
  digest by `(path, size, mtime, inode)`: `os.utime` plus a same-length in-place
  write leaves every one of those fields identical while the content changes
  (R0252 ships that as a test).
- **Stop latency is measurable, so measure it instead of arguing it.** Plant a
  flag file mid-work with its own path — never `<queue_root>/logs/<node>.abort` —
  and time the exception. R0252: `0.0026` s mid-hash, `0.0039` s in the training
  loop, `0.0713` s in `score_panel`.

  **Those three are site-conditional and are not the node's stop latency
  (review-0252-01 §H, corrected 2026-08-11).** They measure the latency of a poll
  that is *already installed*. R0252's own attempt-1 cooperative stop — the first
  real end-to-end stop this program has performed, on the runner's own flag, in
  band, no signal — took **`93.135091` s `= 37.09x` the ceiling**, because the
  flag landed while the node was inside `_write_sized_file`, which has no abort
  read, and the gate was not constructed until after it returned. The shipped
  node still pays `144.50039366001147` s `= 57.55x` on its top rung. **The census
  and the stop-latency controls cover instrumented stages only**; a region that
  polls zero times emits no gap and is invisible to both.
- **A poll-coverage denominator is not optional.** `roundreport` prints a
  poll-coverage table beside the census maximum, and it read `not instrumented`
  for every R0252 node — so `0.5318989691995224x` was a maximum over an unknown
  fraction of a `2042.770` s node. Every node must emit `observed_span_s` (the
  **union** in wall time of the intervals its poll record covers; aliases
  `polled_span_s`, `poll_window_s`, `covered_wall_s`, `instrumented_wall_s`) at
  the top level of an artifact whose **filename contains the node id**, which is
  how the tool finds it. **A maximum computed over unknown or partial coverage is
  not a binding interval and must never be quoted as one.**
- **One `fit()` on the 2M treatment cannot exceed `236,406` batches**
  (`118,203`/epoch x `n_epochs=2`), so the `~4.1M` batches a 10 h node draws are
  unobservable at that rung by any horizon. At `230,000` batches the per-batch
  tail IS identified — ladder spread `4.806` against the `10.0` limit, shape CI
  `[0.735, 0.873]`, return level `0.2276x` the ceiling with its whole bootstrap
  interval under it (R0252). The distribution-free bound still allows `53.4`
  exceedances; closing that needs ~`12M` batches, i.e. a larger substrate — and
  that remains **open**: it is not worth the GPU time at this rung.

  **Qualified 2026-08-11 (review-0252-01 §G).** That identification holds *at the
  registered threshold*. The same pre-registered ladder's `0.995` rung puts the
  return level at **`1.0939161465868854x` the ceiling** with fitted shape
  `ξ = 1.0094945831788853` — the infinite-mean regime, outside the published
  bootstrap interval. `spread ≤ 10.0` is a loose criterion that admits fits which
  straddle the ceiling, and this one does. Note also that R0251's estimator emits
  `why_it_is_fragile` **unconditionally**, so it contradicts `identified: true`
  whenever a fit is identified; read the field, not its presence.
- **The binding abort interval is not necessarily in the training loop.** R0251
  installed per-batch polling in `basemap/pumap/` and cut the widest gap
  *inside* `fit()` from `1.7305 s` to `0.11697 s` (14.79×) — while the round's
  actual widest gap was `1.9805 s = 0.7887×` the ceiling, in a `score_panel`
  call in a different node, and the next-worst was a single `sha256` over the
  substrate that projects to `25.9–26.7×` the ceiling at 100M. Fixing the loop
  does not make a node stoppable. Measure the whole node stage, and use
  `roundreport`'s generated abort-poll gap census rather than nominating a
  figure — the census exists because R0250 and R0251 each led with a smaller
  gap while a larger one sat sealed in another artifact.
- **The write stall is a device writeback event, not a write-unit-size effect —
  do not retry the smaller-write-unit fix.** R0253 concluded its `1.109×`
  breach came from one 64 MiB `os.write` and proposed a smaller unit.
  Review-0253 replicated the 49 GB rung **seven times**: an 8 MiB unit moves
  the median `11×` and p99 `~700×` and the **maximum not at all** (`1.58–1.79 s`
  against `1.48–2.30 s` at 64 MiB, matched load). Measure the stall
  distribution across `fsync` cadences and `O_DIRECT` **before** spending GPU
  on anything downstream — if writeback is the mechanism, every remedy aimed at
  the write unit is wasted. A second shipped interval, the final `fsync` at
  `0.962761×`, was also absent from R0253's list.
- **The write stall is in the FLUSH, and flush cadence bounds it (R0254, as
  corrected by review-0254-01).** Holding the write unit at 64 MiB and varying
  only the flush discipline over `49,152,000,000` B, `n = 5` each. **Read the
  corrected figures, not R0254's published ones:** its `stall_verdict` omitted
  in-loop flushes, so **`o_direct` at `0.035147×` is the best arm, not
  `fsync_32mib`**, whose true worst interval is **`0.0646×`, not `0.010917×`**,
  and cadence moves the worst interval **`9.10×`, not `43.64×`**. Two of five
  adjacent orderings overlap at `n = 5`, so the ranking is not fully resolved at
  that sample size.
  - **Deferring the flush concentrates the cost into one unpollable syscall at
    `close`** — `fsync_final_only` paid `14.4`–`19.9` s every repetition, and
    that arm is the source of R0254's `7.936199×` headline. This point survives.
  - **`sync_file_range` is NOT a demonstrated negative result.** Its `1.326202×`
    is **87–92% `posix_fadvise(DONTNEED)`** over 45.8 GiB — measured at
    `62 ms/GiB` — so the arm is confounded by the advice call, not evidence that
    write-behind is worse than a 2 GiB `fsync`. Do not cite it as one.
  - **R0253's breach was never unexplained, and never failed to reproduce.**
    R0253's writer **times no `os.write` at all** — every interval it published
    is a poll-to-poll gap, and its own flush-site gaps bound write+hash at
    `0.0398 s` at the breaching rung. So its `2.784222 s` could only have been
    the 2 GiB `fsync`+`fadvise`. R0254's own `fsync_2gib` arm reproduces it at
    `1.434`–`1.477 s`, and review-0254 reached `1.992 s` solo and
    **`2.722 s = 1.084×`** replicating R0253's exact semantics under a doubled
    writer. R0254's "`0` of `21,990` `os.write` calls breached" refuted a claim
    R0253 never made. **The general lesson: before reporting a non-reproduction,
    confirm both rounds measured the same quantity.** Two rounds talking past
    each other cost a full round here.
  - `vm.dirty_*` tuning is the untested lever and is global/root-owned, so it is
    not a round's to change.
- **Install the hook where the runner actually dispatches, and derive the entry
  list mechanically.** R0253 installed `install_stop_hooks` on 19 ladder-train
  entries and proved it three ways — but the proof resolved `run_train` /
  `run_panel` while the runner resolves `run_job`. Across all 305 queue
  manifests, **0 of 206 dispatched handlers were among the 19**. The honest
  denominator is the **281** binding `run_*` entries R0253 published, not the
  author-nominated 19; 5 binding entries inside the live ladder modules carry
  no install at all. A hand-nominated entry list with no completeness check is
  not evidence of installation.
- **An AST audit that accepts unreachable code is not an audit.** Review-0253
  planted `if False:`, a shadowed no-op, and a deferred lambda against the
  release's own auditor; all three passed. And a positive control that
  re-implements the guard it is testing tests itself, not the shipped code —
  one of R0253's four did exactly that. A control must exercise the shipped
  path or it certifies nothing.
- **Coverage has to be earned by the layout, not by emitting the field (R0254).**
  A node that does all its work and *then* polls three times in a row seals a
  perfectly honest `observed_span_s` of `1.1240976164117455e-05` against a
  `1.5769093580020126` s node — `0.0007%`. That is review-0252-01 §H's pre-gate
  shape in miniature, and R0254 shipped it on its first attempt. Construct the
  gate and the coverage window **before** the work and poll between stages; assert
  the ordering by AST (gate line before the first expensive call, and a minimum
  read count inside the window). With the fix the same node reported `56.0%` and
  the writeback node `96.6%`.
- **Installation is not enforcement.** R0253's hook landed on entries where no
  `AbortPollGate` is ever constructed — 17 of 19 build no gate at any depth, and
  18 write loops exist in the release of which 1 polls. Those entries emit no
  gap series at all, so their latency is *silence* rather than a measured zero.
  Check for the gate, not just the call.
- **A gate's family never grows to include the maps it judges.** The Phase 3
  gate is fitted on the 2M universe and judges rung maps from outside. Adding a
  judged map to the fitting family re-creates the v0 defect exactly — the
  identity then guarantees its own pass. Ask of every qualification: *which
  cells was this floor fitted on, and is the map being judged one of them?*
- **Close a power gap by adding cells, not by loosening the estimator.** The
  owner's 2026-08-11 ruling took `MAD_n` — the more robust, less powerful
  choice — and bought the power back with 13 more seeds to n = 29, rather than
  taking a higher-powered estimator with shallower invariance. Power and
  robustness are not a fixed trade when seeds cost ~0.25 GPU-h each.
- **Never tune to preserve a published pass.** `c8-seed42` was the
  strongest-looking result in the R0250–R0251 sequence and review-0250 showed
  it was **estimator-contingent**: choosing the estimator chose whether it
  reproduced. The standing instruction is that such a cross-check resolves
  however the new fit lands, and a fit that breaks it gets published breaking
  it. Retro-fitting a choice to keep a prior result is how a coincidence
  becomes a finding.
- **Publish attainability and detection power beside every floor.** R0219's
  "4/4 pass" and R0225's "0 failures at n = 8 under k = 3.187" were both
  theorems about their n, not evidence about their maps. A floor published
  without its power invites that reading again, and this program has taken it
  twice. **And publish the power that matches the floor's sidedness** — R0255
  published one-sided power beside its two-sided purity *bands*, overstating
  their sensitivity: the true two-sided figure at −2σ is `0.19382`, not
  `0.30035090040737566` (review-0255).
- **Compare gates at a matched false-alarm rate, never at raw power.** The
  R0161-versus-R0255 comparison is size-confounded: at face value the n = 29
  `MAD_n` gate looks weaker (`0.30035` against R0161's `0.5520` at −2σ), but at
  **R0161's own 8.58% false-alarm rate it delivers 68.9%** — it is the stronger
  instrument, not the weaker one. A power number without its false-alarm rate
  beside it is not comparable to anything.
- **Seed count has an asymptote; do not reach for more seeds by reflex.** The
  n = 29 gate's power is structurally capped — 95/95 asymptotes at **63.9%**,
  and n ≈ 130 buys only 50%. The owner's 2026-08-11 ruling correctly bought
  power with 13 cells at ~0.25 GPU-h each, but that lever is now near its end.
  Further sensitivity has to come from the metric or the design, not the family
  size.
- **A control can be defeated by a variable that is used, just not used for the
  thing being claimed.** R0255's `independence_control` built a `perturbed`
  family, counted it into `cells_perturbed`, and then fitted the *unperturbed*
  one — so the count made the artifact look like an experiment had run while
  both arms compared the baseline against itself. They would have reported
  `true` for a fit that read every held-out cell. A plain dead-store check
  misses this; `vacuouscheck` now flags both `dead-perturbation` and
  `reported-not-tested`. **Ask of every positive control: does the planted
  defect reach the function under test, or only the report?**
- **Check which implementation was measured before believing an infeasibility.**
  R0259 reported the 100M fit needed `395.73` h/epoch and could not be built —
  and it had measured device-fp16 X plus a host **fp32 disk memmap**, when the
  plan's Phase 2 specifies **host-int8 residency** ("38 GB for 100M×384 int8").
  On the planned path the same update costs `0.0019097` s against `1.8586` s —
  **973×** — and the whole train is **~10.5 h**. Int8 is also what makes it fit
  at all: int8 X + endpoints + float64 CDF is `78.8` GB of `119` GB, where fp16
  X would be `117.0` GB. A cost measured on an implementation the plan already
  rejected is not evidence about the design.
- **The training unit is `lr_horizon` updates, not epochs.** Trainers stop on
  `lr_horizon` (`core.py:26-37`); at 100M that is
  `ceil(1e6 × 2,511,103,254 / 603,086,368)` = **4,163,754 updates**. "Epoch"
  appears nowhere in the trainer. Quoting a per-epoch cost invents a unit the
  code does not use — and a fit gathers `2 × batch_size` rows
  (`edge_list_dataset.py:776-777`), so a probe that gathers one batch has
  covered **half** an update.
- **A recorded version is not a pin.** R0259 relied on numpy's pairwise-sum
  split for a bitwise identity, recorded `2.4.4`, and never enforced it —
  `assert_pairwise_rule()` never runs in the 100M node. An identity that holds
  by implementation detail must assert the implementation at run time or it is
  a latent break on the next upgrade.
- **A residency claim can be true of a name and false of its backing.**
  `HostStreamEdgeSampler`'s "host-resident" copy is a no-op — handed a memmap it
  stays file-backed — and `_src_h` is not even an `np.memmap` (a base view), so
  an `isinstance` reader rule mis-classifies it. Likewise `load_array_polled`
  allocates `MAP_SHARED`, which **no "anonymous host memory" guard in this
  program can see**. Check the backing, not the label.
- **Fix the scale estimator, not the multiplier.** `mean − kσ` is self-loosening
  for *any* `k`: an outlier inflates `s` and lowers the floor, and the 95/95
  floor actually moves **1.47–1.50× further** than `mean − 2σ` under the same
  injection. But "no variance-estimated floor is outlier-robust" is **false** —
  `median − 3·MAD`, a 1-trimmed `mean − 2s`, and a fixed margin off the median
  all move **exactly 0.0** under a 3σ injection (Review 0225). Use a robust
  scale. Note also that the 95/95 change bought calibration at the cost of
  strength: new-cell false-fail fell from 5.06% to 0.98%, but k256
  over-separation headroom widened 1.85×, a roughly 5× weaker gate.
- **`density_v2` is not currently a sound acceptance criterion.** A single
  anchor of 4,000 — row `1449227`, which has 1,377 duplicate coordinates and
  therefore `r_hd == 0` — supplies roughly two-thirds of its value. Dropping it
  moves the family mean `0.4421 → 0.1544`, blows `2σ/mean` from `1.93%` to
  `26.03%`, and leaves cell ranking correlated at Pearson **−0.047** (Review
  0225). Gate on FFR and the two purity fidelities; carry `density_v2`
  **descriptive-only** until the anchor set excludes degenerate `r_hd == 0`
  rows. This supersedes the earlier rule below about not narrowing the metric
  set: the exclusion is now same-universe measured evidence, registered here.
- **`mean − 2σ` is the wrong instrument, and it is self-loosening.** An outlier
  inflates `s`, which *lowers* the floor — so the cell a gate should catch makes
  the gate laxer, monotonically worse the bigger the outlier. Seed 48 widened
  R0222's admissible k256 band by **73%** (`[0.9801, 1.0203]` → `[0.9661,
  1.0351]`) by failing it (Review 0222). Use a proper **95/95 tolerance
  interval** instead, with the sample-size-dependent factor (`k = 3.187` at
  n = 8), which is what "a floor a conforming cell clears 95% of the time"
  actually requires. R0161 and R0193 carry the same defect.
- **Do not fold a two-sided ratio metric onto one side and then gate it.**
  `purity_fidelity` is built from a ratio whose ideal is 1.0 in *both*
  directions, and the fold about 1.0 manufactures significance: seed 48 reads
  z = 2.159 folded but **z = +1.92 unfolded** on the log-ratio scale, because
  the family centres at `r̄ = 1.0086` rather than at 1.0. Gate the unfolded
  log-ratio two-sidedly, or state plainly that the folded floor is descriptive.
  A folded floor also cannot distinguish over-separation from under-separation,
  which are different failures.
- **A mean−2σ gate needs n ≫ 4.** At n = 4 the identity `max|x − x̄| / s ≤ 1.5`
  makes it *arithmetically impossible* for a defining cell to fail its own
  mean−2σ floor, so "4/4 cells pass" is a theorem, not evidence (Review 0219).
  The σ itself is barely estimated: its 95% CI at n = 4 spans `[0.57s, 3.73s]`,
  and jackknifing R0219's floors moved them 2.1–2.5%, with the k256 floor
  shifting by more than its own 2σ band when one seed was dropped. n = 8 fixed
  the jackknife but not the underlying estimate: the floor's own sampling sd is
  still `0.632σ` there, and a conforming new cell false-fails **5.05%** of the
  time against a nominal 2.3% (Review 0222). Register gates from **≥ 16 seeds**
  for cross-treatment use, state n next to every floor, and never quote a
  folded failure rate beside a normality argument — R0222's "~17%" was the
  folded rate where the argument implied 6.1%.
- **Do not narrow the gated metric set on evidence from another universe.**
  R0219 was built on FFR and purity alone, excluding `density_v2`, on the
  strength of R0214 — measured on *jina*, at n = 2, where a near-zero
  correlation inflated the relative spread. On MiniLM the ordering reverses:
  density's 2σ band is 2.05% of mean against FFR's 4.71%. R0161 and R0193 both
  seal `density_v2` floors under accepted reviews, so the round's claim that it
  is "never gated elsewhere" was simply false, and it propagated into a release
  module docstring. Two independent reviewers also note the reversal is *itself*
  unresolvable at n = 4 (F(3,3) = 5.31 against a 15.44 critical value). Carry
  the accepted six-metric set forward, and change it only on same-universe
  evidence registered in advance.
  **Settled by R0222:** the claim is retracted (dated correction appended to
  result-0219), `density_v2` is gated again on MiniLM, and at n = 8 it is the
  *tightest* of the four metrics (2σ/mean `1.931%` against FFR's `4.114%`). Two
  of the accepted six — `heldout_recall_at_10` and `projection_ffr` — are
  **unavailable** on this universe rather than excluded: neither is computable
  without a held-out projection reserve, which Phase 1 never built. Register one
  before the Phase 3 mid-scale gate family if the full six-metric set is wanted
  there.

## Rough total

~55–75 GPU-h ≈ 3–4 days of the 5090 end-to-end, dominated by the 50M/100M
graphs and trains. Jina-100M remains a separate later program (needs
~65–85 GPU-h of embedding first; can run as background tranche filler in the
style of R0126/0127/0139–0145 once this program is underway).
