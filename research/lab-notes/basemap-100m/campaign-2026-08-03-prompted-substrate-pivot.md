# Campaign 2026-08-03 — prompted-substrate pivot (owner-issued)

**Status:** COMPLETE (owner review 2026-08-03, after R0160–R0179). All branches
terminal: Track P delivered (four-seed family R0160 + gate registration R0161);
Track Q's 8M rung is an accepted **fixed-dose** negative (R0171: density 0.0900
vs 0.1913 floor at 0.3391 positive draws/edge vs 1.3743 at 2M — the dose
confound is unresolved and is the successor campaign's P0); Q3 stayed blocked
(R0169 never runnable, R0173 probe pack failed disjointness); Track R delivered
by R0178 after two audit failures; Track S ran as R0174 (k15 preserves the
restoration stack); Track C partially delivered (R0175 aUMAP baseline; NUMAP
killed under the dependency rule; R0179 GrEASE failed on a known
`normalize_data` root cause). No remaining launch authority — see
`campaign-2026-08-03-dose-ladder-and-baselines.md`.
**Original scope:** owner-issued campaign authority for 2026-08-03 → 2026-08-04
(~10–12 GPU-h). Superseded the completed
`campaign-2026-08-02-density-forensics-and-scale.md`.
**Context:** the 08-02 campaign (R0153–R0159) plus
`../guides/basemap-trajectory-review-2026-08-01.md`.

Guidance, not launch authority: every experiment is preregistered as a normal
numbered round (protocol v2.1). Fresh round numbers **≥ 0160**.

## Why this pivot (the 08-02 evidence in four lines)

1. R0153: density restores with the historical row universe at 2M — but
   R0156 showed the fix **does not scale** (12.5M historical-prefix fails
   density 0.1705 < 0.1759 and four functional gates).
2. R0154/0158/0159: the row-policy effect is **seed noise** — paired
   drop-minus-raw flips sign on every metric, and raw seed-45 FFR (0.5586)
   falls *below* the frozen floor (0.5598). The raw 2M gate family adjudicates
   coin flips.
3. R0157: the native `Document: ` prompted 2M maps are the **healthiest
   artifacts in the program** — density-v2 0.2260/0.2309 and native FFR
   ~0.638 on their own universe, versus ~0.56 FFR and 0.156–0.216 density
   across the raw family.
4. Production always required the prompted convention (the prompt debt gates
   any latent-scope publish), and the 20-language prompted corpus is now
   complete (~25.8M rows).

Therefore: stop spending GPU rescuing raw-universe gates. Build the prompted
atlas ladder, with floors calibrated from seed families **from the start**, and
change **one variable per rung** (the R0156 package-design lesson: selection +
graph degree + scale changed together → an uninterpretable negative).

**Owner decisions recorded here:**
- The R0159 margin artifact is **not adopted** for the raw universe; raw floors
  stay frozen (R0134's block stands) and the raw 2M family is retired as a
  research instrument except as comparison context.
- Its **methodology** (family mean − 2 × sample SD, n ≥ 4 seeds) IS adopted as
  the registration method for the **new prompted-universe gates** — a fresh
  registration for a new universe, not a change to any registered raw floor.

---

## Track P (P0) — prompted 2M floor family

**P1 (~2.6 GPU-h).** Train prompted 2M seeds 44 and 45, byte-exact reuse of the
R0113/R0115 prompted source, graph, and recipe (no graph builds; only the
model/optimizer seed varies). Full native-prompted panel each — density-v2,
FFR, purity k256/k1024, projection FFR, held-out recall@10 — every value
transcribed into the result.

**P2 (CPU-only).** Four-seed synthesis (R0115 s42, R0117 s43, P1 s44/s45):
per-metric family mean and sample SD, and **register the prompted-universe
gate family as mean − 2·SD per metric**. This is a new registration for the
prompted universe; it does not touch any raw floor. Preregister before P1
results exist that the formula is binding — no post-hoc margin shopping.

## Track Q (P0) — prompted scale ladder, one variable per rung

**Q1 staging + census (CPU-only).** Assemble the prompted English corpus
(R0116 FineWeb+RPJ 5.727M + R0120 Pile 3.399M ≈ 9.13M rows) from the sealed
tranche artifacts into a canonical training layout under
`/data/latent-basemap/` (content-addressed copy, manifests preserved; the
tranches currently live only under `runs/*/artifacts`). Publish ordered
selection SHA and per-corpus row ranges for the 8M rung before any GPU work.

**Q2 — 8M English prompted rung (~3 GPU-h).** Scale is the ONLY change from
the calibrated 2M family: same recipe, same graph construction (same k as the
2M prompted family), same dose rule, seed 42, first 8M rows of the Q1
staging order. Prompted eval universe built exactly the R0113/R0037 way at 8M
(anchors, held-out queries, exact truth). Gates: the P2 prompted family gates
where universe-commensurate, plus scale-relative retention versus the 2M
family (R0132-style ratio gates, preregistered). Every metric transcribed,
density-v2 included.

**Q3 — 12.5M diverse prompted rung (~3.5 GPU-h, conditional on Q2 passing).**
Adds the second variable: the multilingual mixture. Selection = the exact
R0132 `U12` row set mapped to its prompted embeddings (population-matched to
the raw 12.5M arm, so the raw-vs-prompted contrast at scale is defensible;
Polish stays held out of training per the R0143 provenance rule). Same recipe
and graph construction as Q2. Gates as in Q2 plus the 19-language relative-FFR
and Polish OOD retention stack. If Q2 fails its gates, Q3 does not launch —
report the N-scaling failure on the prompted substrate and stop.

## Track R (P1, ~0.3 GPU-h) — prompted OOD universality panel

Re-embed the 11 R0142 probe sets with the `Document: ` prefix (~0.15 GPU-h),
then run the R0142 panel against the prompted 2M maps and (when it exists) the
Q2 map, with matched prompted-FineWeb controls. Questions: does the prompted
substrate improve domain retention, and does the TwoNN intrinsic-dimension
association (pooled ρ ≈ −0.44 on raw) replicate? Feeds the owner's publication
work directly. Diagnostic, non-gating.

## Track S (P2, optional raw forensics — only if Q stalls)

One 2M cell isolating the graph-degree confound R0156 left open (the
restoring 2M cells were k50; every failed scale rung is k15): historical rows,
current trainer, **k15** graph, seed 42 (~1.4 GPU-h). Only worth running if
the prompted ladder is blocked and GPU would otherwise idle.

## Housekeeping (standing, CPU-only)

- **New standing rule (from R0156's 2.05 GPU-h loss):** every eval-side
  input — compact mappings, reference archives, truth files — is authenticated
  in preflight or a cheap first node **before** any multi-hour train node runs.
- Do not issue generic manual `request-review` events until the CLI identity
  bug from the R0159 recovery is fixed; rely on the automatic exact-identity
  result event.
- NUMAP/aUMAP: prepare a dedicated non-immutable env CPU-side (outside any
  release checkout) so a future campaign can run Track C without dependency
  friction. No GPU, no queue time.

## Scheduling

Priority **P → Q → R → S**; GPU never idles on CPU staging or review waits.

1. Launch **P1** immediately (byte-exact reuse, minimal prep); run **Q1**
   staging CPU-side in parallel.
2. **P2** (CPU) when P1 lands; prep **Q2** while its review completes — Q2
   consumes P2's gate registration as a premise, so wait for that review
   before the Q2 quality claim (launch the Q2 train under preregistered
   provisional gates if the review is the only thing pending).
3. **Q3** only on a Q2 pass. **R** in any gap. **S** only if Q is blocked.

Standing rules restated: preregister before running; ≤8 GPU-h per queue; prep
wall ≤ max(25%, 10 min); CPU smoke before model-producing rounds; `roundreport`
for mechanical sections; density-v2 transcribed in every result; topic-log
entry per round; preserve failed attempts; owner pause or instruction wins.
Raw registered floors remain frozen; no production, publishing, SAE-readiness,
or registry-promotion claim without independent review.
