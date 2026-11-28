# Jina language replay: completed, no deployment candidate

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card007-movement.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card007-movement-arrays.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card007-reception.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card007-reception-perq.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card007-crossgroup-perq.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/cards006-007-final-audit.json`.
**Models:** `gsv:/data/latent-basemap/sandbox/jina-ladder-2m-s0/replay-updates/`.

Codex completed CPU scoring and consolidated corrections after the Claude runner hit its session limit. Training finished normally; no extra GPU training was used for this review.

## Verdict

Coverage hypothesis **FAIL**: OUT confirmation p99 0.217673 versus IN 0.236767; ratio 0.919, above the required 0.5. Paired query bootstrap95% interval for OUT−IN p99 is [-0.039947, +0.003767], including zero. The tested200K-bank/.02-weight recipe did not demonstrate the preregistered large improvement; smaller effects remain unresolved.

**Neither arm passes deployment criteria.** Coverage and deployment verdicts are separate; original cards004/005 are not retroactively changed.

## Matched experiment and measurement

IN adds teacher preservation on200K original active-training anchors; OUT adds equal preservation on200K old-content examples excluded from both training draws and the full original evaluation seal. Both start from the original pre-arrival head, use the same final graph and retain the original anchor loss. Added replay weight.02,819 rows/update, batch16384, seed42, separate replay RNG; no new graph or embeddings.

Jina banks are10K/old language across English+19 non-Chinese languages; English registers follow original active-anchor proportions. Confirmation20K is1K/old language. The2M final graph uses the earlier50K Chinese replacement design, not row-count growth.

All movement below is a fraction of the fixed original centroid-p90 radius **17.47584866**, after rigid rotation/translation fitted on original active anchors only. No scale fit. Teacher and student consume identical stored FP16 bank inputs; the existing seal uses identical L2 normalization for all heads. Raw native movement and per-point IDs are also saved.

## Wholly unseen confirmation movement

| Model | Mean | p95 | p99 | Fraction >.05 radius |
| --- | ---: | ---: | ---: | ---: |
| anchored | 0.014111 | 0.043528 | 0.248062 | 4.58% |
| in | 0.012876 | 0.042727 | 0.236767 | 4.53% |
| out | 0.012198 | 0.046585 | 0.217673 | 4.71% |
| unanchored | 0.326207 | 0.607985 | 1.067505 | 96.48% |
| fresh | 0.487036 | 1.258421 | 1.782674 | 97.97% |

The confirmation cohort excludes all replay banks, both graph-training draws and the old seal. Each arm holds its own replayed rows much more tightly, but those are fitted examples and different sets across arms. Use the shared confirmation cohort for the causal comparison.

| Replay arm | Own-bank p99 | Old sealed-query p99 | Confirmation criterion1 |
| --- | ---: | ---: | --- |
| in | 0.011788 | 0.227110 | FAIL |
| out | 0.017226 | 0.193581 | FAIL |

Old sealed queries exclude Chinese:26400 queries across22 cohorts (three English registers plus19 other languages). Confirmation is balanced across20 languages; the two supports are distinct.

## Quality and deployment guards

| Arm | Arrival B250 | Gain over frozen | Arrival B2000 | Old-quality guard | Arrival-retention guard |
| --- | ---: | ---: | ---: | --- | --- |
| in | 0.323667 | +0.150833 | 0.739111 | FAIL | FAIL |
| out | 0.315722 | +0.142889 | 0.724056 | FAIL | FAIL |

Old-quality guards use equal-cohort mean loss≤.005 and worst-cohort loss≤.01 versus frozen at BOTH budgets. Arrival-retention requires no loss>.005 versus the original anchored model at either budget and positive B250 gain with pairedCI>0; Jina additionally requires Chinese gain≥.03. All gates use unrounded values.

Vietnamese B2000 loss is1.506 percentage points for IN and2.056 points for OUT; both exceed the1-point guard. OUT also fails the old-cohort mean B2000 guard (loss.006939). Chinese B250 recall remains far above frozen(.172833), but falls to.323667(IN) and.315722(OUT) versus original anchored.329111. IN misses the.005 retention threshold by.000444; do not round it into a pass. OUT also loses more Chinese B2000 quality.

OUT−IN Chinese recall differences are−.007944 atB250 (pairedCI[−.014389,−.001942]) and−.015056 atB2000 ([−.021556,−.009108]). Thus the modest movement point improvement carries measurable quality costs in this comparison.

A secondary comparison against original anchored alone is more encouraging on one metric: OUT confirmation p99 drops.248062→.217673, difference−.030388 with a separate paired bootstrapCI[−.059014,−.001378]. This suggests a modest p99 improvement over that baseline, while the primary OUT-versus-IN test remains unresolved and quality/deployment criteria fail. It is not a deployment promotion.

## Connections between arriving and old content

Conditional B250 true-neighbor recovery outside the arriving group: 394 eligible queries, 2218 truth edges. DINO counts neighbors outside ALL synthetic groups (including diagnostic references); Jina counts non-Chinese neighbors. These are different group definitions.

| Head | Per-query recovery | Edge-weighted recovery |
| --- | ---: | ---: |
| frozen | 0.374502 | 0.471145 |
| anchored | 0.305021 | 0.440938 |
| unanchored | 0.282583 | 0.417944 |
| fresh | 0.270772 | 0.421100 |
| in | 0.312180 | 0.449053 |
| out | 0.310477 | 0.443192 |

OUT−IN conditional query recovery is-0.001703, pairedCI[-0.014022,+0.011170]. Hits/denominators and IDs are persisted. Natural corpus-weighted query quality is recorded separately in the reception JSON; it does not change the reference distribution or equal-cohort gates.

## Cost, counters and review limits

- in: fit2323.3s,140000 successful positive-LR optimizer updates;140056 attempted batches,56 AMP skips; device_fp16, constantLR.0001, no grouped/reuse environment.
- out: fit2316.8s,140000 successful positive-LR optimizer updates;140062 attempted batches,62 AMP skips; device_fp16, constantLR.0001, no grouped/reuse environment.

The card originally called the140K cap attempted steps; actual counters show it advances completed optimizer updates, excluding overflow skips. The same core mechanism was used throughout; no dose change was made after results. Matching sampling algorithms/seeds does not imply identical edge identities after skipped batches or model-adaptive ranked negatives.

All three inference snapshots35K/70K/140K and epoch-boundary resume checkpoints were validated. Four-arm occupied time totals9704s=2.696GPUh; charged batch time10244s=2.846h includes540s prep/abandoned-attempt accounting. Historical cumulative ledger≈10.816h has estimated components; it is not a new exact all-program GPU-occupancy measurement.

Thresholds were specified before training. Reporting code was repaired after DINO results, with original receipts preserved: old-seal cohort filtering, matched inputs, explicit centroid radius, unrounded gates, required-control checks, IDs and movement arrays. Six regression tests pass; independent array/identity/percentile checks and separately seeded p99 bootstrap support the verdict. Single seed/update; query uncertainty is not seed variability, and these measurements do not prove an OOD/density mechanism.

The original frozen projection pipeline remains usable. Neither replay arm is promoted. No extra training is launched; the saved checkpoints support further CPU dose/example diagnostics if useful.
