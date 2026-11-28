# Owner decisions pending

Open items that need an owner ruling. Nothing here blocks a round from running;
each is flagged honestly under the current rules until it is decided.

---

## 1. Redefine the preparation-wall bound — escalated by three consecutive reviewers

**Raised:** 2026-08-08 (reviews of R0216, R0218, and R0219)
**Status:** open

### The issue

The preparation-wall bound caps time spent preparing a round. It has been
crossed in each of the last three rounds:

| round | spent | bound | ratio |
| --- | ---: | ---: | ---: |
| R0216 | 0.5776 h | 0.175 h | 3.30× |
| R0218 | 0.4602 h | 0.1667 h | 2.76× |
| R0221 | — | — | 2.75× |

**Review 0221 calls the ruling "overdue" — this is now the fourth crossing.**

No reviewer treated a crossing as a downgrade, and all four independently
recommended the same fix: the bound is measuring the wrong thing. The overage is
dominated by writing science code, writing results, and responding to review
findings — not by preparation. R0218's crossing was additionally *over-charged*:
one shared commit of 2,504 insertions covering **two** rounds' code was billed
entirely to R0218.

The incentive is backwards. As written, the bound penalises exactly the
behaviour the protocol exists to buy — careful implementation and thorough
responses to reviewers.

### Recommendation

Redefine the bound to cover preparation only, explicitly excluding
result-writing and review-response time, and allow a shared implementation
commit to be split across the rounds it serves.

---

## 2. Reclaiming pre-R0200 run artifacts — 705 GiB, needed before Phase 3

**Raised:** 2026-08-11 (15-minute monitor check-in)
**Status:** open — **not urgent for R0251, urgent before the 100M ladder trains**

### The issue

`gsv:/data` is at 92% (285 GiB free). `gsv:/data/latent-basemap/runs` holds
1.2 TiB, of which **705 GiB is rounds below R0200** — pre-program and Phase 0
work. The four largest:

| round | size | last access |
| --- | ---: | --- |
| round-0238 | 145 GiB | 2026-08-09 |
| round-0224 | 68 GiB | 2026-08-08 |
| round-0065 | 60 GiB | 2026-07-26 |
| round-0025 | 55 GiB | 2026-07-20 |

R0065 and R0025 alone are 115 GiB untouched for two-plus weeks. R0238 and R0224
are recent and in the active hash chain; they are *not* candidates.

This was surfaced by a stale-baseline alarm ("disk fell 366 GiB"), which was
Phase 2's 100M graph build spending it as designed — not a leak. Nothing over
1 GiB had been written in the preceding three hours.

### Why this is not being acted on

Deleting a round directory destroys sealed artifacts that later results cite by
hash. The standing rule from the R0237 substrate deletion is that nothing goes
without (a) a `cmp`-class proof the content is reproducible or redundant, and
(b) a `RECOVERY-*.md` note carrying the sealed hashes and a regeneration
script. That work has not been done for any pre-R0200 round.

### Recommendation

Before Phase 3 begins, audit rounds below R0200 for artifacts no published
result cites by hash, and reclaim only those, each with a recovery note. Do not
reclaim by age. If Phase 3 needs space sooner than that audit can be done, the
honest lever is R0065 + R0025 (115 GiB, pre-program) — but only after
confirming no `result-*.md` or `review-*.md` in `basemap-100m/` references
their hashes.

---

## 3. Which scale estimator the n = 16 gate uses

**Raised:** 2026-08-11 (R0250 §B4/§B6, sharpened by review-0250 and R0251 §B)
**Status: DECIDED 2026-08-11 by the owner.** Ruling below; the analysis that
led to it is retained beneath for provenance.

### The ruling

> Register the Phase 3 gate on **`MAD_n`**, and close the power gap by
> **extending the family** instead of trading robustness away: train **13 new
> 2M seeds** under the **unchanged R0217 treatment** (**2M universe only** —
> rung maps are judged by this gate, never added to its family), pool them on
> the **frozen panel**, and re-fit the calibrated `MAD_n` floors at **n = 29**
> per **R0234's calibration method**, publishing **attainability and detection
> power beside the floors**. The `c8-seed42` coupling **resolves however the
> n = 29 fit lands; do not tune anything to preserve the published pass.**

### What this settles, and what it deliberately does not

The estimator table put `MAD_n`'s cost as power. The ruling declines that
trade: 16 + 13 = **29** is the family size the standing rules called for as
"~29 for real power", so robustness and power are bought together rather than
against each other.

Three constraints in the ruling are load-bearing and must survive into every
round that touches this gate:

1. **2M universe only.** A rung map is *judged* by this gate and is **never
   added to its family**. This is the defect that produced the v0 wrong pass —
   R0195/R0204 qualified on cells that were R0161's own fitting cells, a pass
   guaranteed by `max|z| ≤ (n−1)/√n` before any map existed. A gate whose
   family grows to include the maps it judges stops being a test.
2. **Unchanged R0217 treatment, frozen panel.** The 13 new seeds are new
   *cells*, not a new instrument. Any treatment or panel change makes the
   pooled family a mixed population — which is exactly what R0251's seed-42
   rescore had to be run to rule out for the previous three seeds.
3. **Do not tune anything to preserve the published pass.** The `c8-seed42`
   reproduction was the strongest-looking result in this whole sequence, and
   review-0250 showed it was *estimator-contingent* — choosing the estimator
   chose whether it reproduced. The ruling forecloses re-deriving that
   contingency at n = 29. **If the n = 29 fit fails `c8-seed42`, that is the
   answer and it gets published as the answer.**

Publishing **attainability and detection power beside the floors** is likewise
not optional decoration: R0219's "4/4 pass" and R0225's "0 failures at n = 8"
were both theorems about their n rather than evidence about their maps, and a
floor published without its power invites exactly that reading again.

### Cost

13 seeds × ~0.25 GPU-h at MiniLM edge counts ≈ **3.25 GPU-h**, plus scoring.
Cheap against the ~8–12 GPU-h Phase 3 itself is budgeted for.

---

### Original framing, retained for provenance

R0250 put two questions to the owner as independent. Review-0250 showed they are
one: choosing the estimator chooses whether the `c8-seed42` cross-check
reproduces. R0251 built the joint table so the coupling is visible rather than
argued. `ffr` floors fitted at n = 16 on the sixteen sealed cells:

| candidate | `ffr` floor | fails `c8-seed42` | min depth | qualifies at n = 13 |
| --- | ---: | :---: | :---: | :---: |
| `Q_n` | 0.3163961 | yes | 0 | no |
| `s` | 0.3134620 | yes | 0 | no |
| `S_n` | 0.3116760 | yes | 1 | no |
| trimmed | 0.3109132 | yes | 1 | no |
| **`MAD_n`** | 0.3055370 | **no** | 2 | **yes** |
| **`IQR_n`** | 0.3050150 | **no** | 3 | **yes** |

The sealed `c8-seed42` value is `0.3075`; the six floors straddle it. All 36
re-derived values match R0250's sealed artifact at delta 0.

**The coupling, stated plainly:** the two candidates that recover the
reproduction are exactly the two that preserve continuity with the standing
n = 13 instrument, and `IQR_n` fails neither held-out cell. **But the
reproduction is not independent evidence for an estimator chosen partly because
it produces it** — R0251 says so in its own artifact. No candidate
Pareto-dominates on the criteria pre-registered before the coupling column
existed, so power is a real cost of `MAD_n`/`IQR_n`, not a rounding error.

R0251 deliberately picked nothing and registered nothing. The choice is the
owner's.

---

## 4. Whether to merge the `memory.high` switch (`f87bc0a`)

**Raised:** 2026-08-11 (measured; see `MEMORY-LIMIT-DECISION.md`)
**Status:** open — **recommendation is merge WITH CHANGES, not as-is**

`f87bc0a` sits on `workshop` branch `runner-signal-safety`, pushed, not merged
to `main`. Nothing running consumes it.

Review-0249 had recorded `memory.high` stretching an allocation 20 s → 68 s.
Re-measurement found that understates it:

- Past the limit the workload **does not terminate**. At 1.2×/1.5×/2.0× of the
  limit: censored > 300 s against a 0.28–0.44 s baseline. 25 MiB past the limit
  took 149 s, the next 8 MiB took 165 s and was still degrading — ~34,000× and
  worsening. `memory.max` kills the identical runaway in **0.25 s**.
- **The commit's own memmap rationale is unsupported.** At 0.25× working set,
  `memory.max` logged 44,969 breach events and **zero** OOM kills — it reclaims
  page cache exactly like `memory.high` (167–169×).
- **8 of 21 registered parameters are timing-derived.** `truthcos_0247`'s 0.906
  goes to **38.15**. The watchdog thread stalls *with* the work loop, because
  the allocating thread holds the GIL through `mem_cgroup_handle_over_high`, so
  the node dies under a **misattributed poll-spacing breach**.
- The 12.0 GPU-h cap is checked **between nodes only** (`runner.py:1226`), so a
  throttled in-flight node never trips it: it goes `STALLED`, holding the flock
  lease and the card, and cannot read the abort flag either.
- Root-scope works (`NOPASSWD:ALL`, lands in `/system.slice`, environment
  survives, unraisable from inside) but has two defects: an unguarded
  `FileNotFoundError` if `sudo` is absent makes **both** branches unreachable,
  and `applied: true` is asserted before launch and never read back.

**A `MemoryMax` ceiling above `memory.high` does not work** — measured,
`high=1G` + `max=1.5G` never reached the ceiling in 180 s.

**The recommended change:** poll `memory.events`' `high` counter on the runner's
existing tick; on nonzero, raise the node's `memory.high` (a livelocked node
resumed in **0.565 s**), *then* write the abort flag so it unwinds its own CUDA
context; record `throttled: true` so the failure is not misdiagnosed as a guard
breach; read the limit back into the receipt; fix the `sudo` guard and receipt
ordering; size limits against resident working set, not the anonymous budget.

**Not measured:** the cost of OOM-killing a process holding a CUDA context —
the one input that would favour `memory.high`, still untested because the GPU
was busy. Worth measuring before the decision if it is close.

---

## Program status at the time of writing

| round | subject | verdict |
| --- | --- | --- |
| R0216 | substrate + exact k15 graph | accepted |
| R0217 | four-seed map family | accepted |
| R0218 | panel scoring of the four maps | accepted |
| R0219 | mean−2σ gate registration | **partial** — floors registered, *not* released |
| R0220 | cuVS graph-builder qualification | running |

Program GPU spend ≈ 1.25 h. The panel costs 0.009 GPU-h, so evaluation is
effectively free; the exact graph is the entire cost of a rung and extrapolates
to ~78 GPU-h at 100M. That projection is what R0220 is testing a cheaper builder
against.

## Two manager errors, recorded

1. **The gate metric set was narrowed on out-of-universe evidence.** The
   instruction to gate on FFR and purity alone, excluding `density_v2`, cited
   R0214 — measured on *jina* at n = 2. On MiniLM the ordering reverses
   (density's 2σ band is 2.05% of mean against FFR's 4.71%), and R0161/R0193
   both seal `density_v2` floors under accepted reviews, so the claim that it is
   "never gated elsewhere" was false and propagated into a release module
   docstring. Both reviewers add that the reversal is itself unresolvable at
   n = 4 (F(3,3) = 5.31 against a 15.44 critical value).
2. **The n = 4 gate is weaker than it appears.** At n = 4 the identity
   `max|x − x̄| / s ≤ 1.5` means no defining cell can fail its own mean−2σ
   floor, so "4/4 cells pass" is a theorem rather than evidence. The floors are
   nonetheless real — 12–16× above a measured untrained PCA-2D baseline — but
   fragile under jackknife.

Both are now written into `guides/plan-minilm-100m-v2.md` under "Rules earned in
Phase 1": gates need **≥ 8 seeds** with n stated beside every floor, and the
metric set is not narrowed except on same-universe evidence registered in
advance. Remediation is queued behind R0220 — four more seeds to n = 8,
rescored on the full accepted metric set.

---

## 5. The registered purity bands are conformity bands, not quality gates

**Raised:** 2026-08-11 (review-0257-01, the first Phase 3 judgement)
**Status: DECIDED 2026-08-12 by the owner — option 2, with option 3 opened in
parallel.** Ruling below; the analysis that led to it is retained beneath.

### The ruling

> Adopt **option 2** — re-register both purity criteria as **one-sided floors
> that fail under-separation only**, recalibrated from the **sealed n = 29
> family** and registered **before any further rung map is judged**. Keep the
> full two-sided band values **published beside every verdict as descriptive
> conformity diagnostics** (including the `k256` above-reference drift), so the
> discarded side is reported, just not gated. **R0257's three FAILs stand as
> published**; re-adjudicate them under the re-registered criterion in a **dated
> addendum, never a rewrite**. In parallel, open **registered design work toward
> option 3**: a reference-anchored quality criterion scoring **deviation from
> ratio 1.0**, with its acceptable-deviation calibration defined on
> **same-universe evidence at more than one N**, in place **before the Phase 3
> mid-scale gate family**; include **`ffr`'s scale-dependence** in that work —
> its PASS here is not quality evidence.

### What each clause forecloses

1. **One-sided, under-separation only.** A map that separates *more* than the
   2M family is not defective, and the old band failed it for improving. This
   keeps the direction that can indicate a real defect and drops the one that
   cannot.
2. **Recalibrated from the sealed n = 29 family.** Not a new family, not a
   refit on new cells — the same 29 cells the owner's §3 ruling built, so the
   gate's provenance is unbroken and the 2M-only family rule still holds.
3. **Registered before any further rung map is judged.** Order matters: a
   criterion chosen after seeing which maps it would pass is retro-fitting, the
   precise defect §3's "do not tune anything to preserve the published pass"
   forbade.
4. **The discarded side is still published.** The two-sided values remain as
   descriptive conformity diagnostics, so dropping a gate does not drop the
   measurement. The `k256` above-reference drift stays visible.
5. **Addendum, never a rewrite.** R0257's three FAILs are true statements about
   the criterion in force when they were made. Re-adjudication adds a dated
   record; it does not erase one.
6. **Option 3 needs multi-N calibration.** A reference-anchored criterion whose
   acceptable deviation is calibrated at a single N would repeat the transfer
   question review-0257 had to settle by experiment.
7. **`ffr` is included in that work.** Its PASS at 6.25M is not quality
   evidence: it is the least scale-invariant metric on the panel (`k_hit` = 10
   fixed against a scaling `k_frac`, moving `4.3–4.9 MAD_n` on scoring N alone)
   and carries the largest family deviation of any metric (`+10.2` to
   `+11.3 MAD_n` against purity's `+6.1–6.7`).

---

### 5-A. Addendum (`k256` only) — restore the two-sided band

**Status: ADOPTED 2026-08-13 by the owner** (signed verbatim; signed text at
`gsv:/data/latent-basemap/sandbox/logs/P3-s5-addendum-draft.md`). Partially
supersedes clause 1 above **for `purity_fidelity_k256` only**; `k1024` and `ffr`
keep the one-sided treatment. New same-universe evidence post-dating the
2026-08-12 ruling (the sandbox collapse/fog program) shows that at `k256`,
over-separation *is* a defect signature — the three 6.25M rung maps sit `+6.14`
to `+6.41` family `MAD_n` above centre, the bead-collapse fingerprint a
one-sided lower floor structurally cannot see. The restored band is R0255's,
re-fitted bitwise from the sealed `n = 29` family (`k2 = 3.147763220676551`):
**`[0.9697263687993266, 1.0550731452902518]`**. The one-sided floor
(`0.9756474051324426`) stays published as a descriptive diagnostic; R0257's and
R0260's records stand, corrected only by dated addendum. `k256`-only because
there the band straddles `1.0` and `1.0` passes; at `k1024` the retired upper
edge `0.7719` fails a faithful map, so option 2 stays in force. This is a
stopgap; option 3 remains the target. **Registered by Round 0263** (with the
ordering positive-control review-0260-01 required).

---

### Original framing, retained for provenance

### What happened

R0257 trained the first three ladder maps (6.25M rung, seeds 42/43/44) and
judged them with the n = 29 `MAD_n` gate registered under your §3 ruling.
**All three failed both purity bands**, breached from above, while passing
`ffr`. Review-0257 reproduced all nine margins to the last digit and
re-derived the floors **bitwise** from the 29 sealed family cells.

Two candidate explanations were on the table — the maps over-separate, or the
gate does not transfer across a 3.125× change in N. **Neither is the answer.**

- **The gate transfers.** Review-0257 ran a matched diagnostic (2M subsample of
  the same universe, centroids refit at the registered `k`, matching
  rows-per-cluster, `k_frac`, `frac·k_clust` and population size at once; its
  control reproduced the family denominator to 4 decimals). The FAIL survives:
  `k256` `1.0916–1.0962`, `k1024` `0.8383–0.8446`, all outside, from above.
  R0257's transfer confound was additionally refutable from numbers R0257 had
  already published — `hi_D_agreement` moves `1.80%`/`0.96%` across the step
  against an `8.6–17.9%` displacement.
- **The band is measuring the wrong thing.** At `k1024` the breach is a move
  **toward** the high-D reference, and the band's upper edge
  `0.7719564268121961` **fails a perfectly faithful map**. The band encodes
  agreement with the 2M family's behaviour, so a map that is *better* than that
  family is failed for being better.

And the `ffr` PASS cannot be leaned on: `ffr` is the least scale-invariant
metric on the panel (`k_hit` = 10 fixed against a scaling `k_frac`; it moves
`4.3–4.9 MAD_n` on scoring N alone) and carries the largest family deviation of
any metric (`+10.2` to `+11.3 MAD_n` against purity's `+6.1–6.7`). Its PASS is
non-conformity that a one-sided floor structurally cannot see.

### Why this is yours and not a round's

Your §3 ruling registered the gate and forbade tuning anything to preserve a
published pass. That was the right constraint and it worked — R0255 published
`c8-seed42` failing, R0257 published all three maps failing. But the ruling
assumed the bands *could* express map quality. Review-0257 shows they express
conformity to the fitting family instead, so no amount of honest gate discipline
makes them a quality gate. **Redefining what the band means is a change to the
scientific question, not an implementation detail**, and the standing rules
forbid a round from narrowing or redefining a metric set except on
same-universe evidence registered in advance.

### The options, with what each costs

1. **Re-register the purity criteria as two-sided *conformity* checks and add a
   separate quality criterion.** Honest about what the bands measure; needs a
   new quality metric defined and calibrated, which is real design work.
2. **Make the bands one-sided in the direction that matters** (fail only
   *under*-separation, since over-separation toward the reference is not a
   defect). Cheap, and it makes the existing family usable — but it must be
   registered in advance and re-calibrated, and it discards genuine information
   about maps that drift the other way.
3. **Judge the ladder against the high-D reference directly** rather than
   against a 2M family's agreement with it. Closest to what the gate was meant
   to do; the largest change, and it makes the n = 29 family a calibration
   artifact rather than the judge.

**Recommendation: 2 as an immediate unblock, with 3 as the actual target.** A
one-sided re-registration lets Phase 3 proceed on evidence we already have,
while a reference-anchored criterion is what the atlas should ultimately be
judged by. Do not adopt 1 without a concrete quality metric in hand — an
honest label on an unusable gate does not unblock anything.

**Nothing should judge a ladder map until this is decided.** R0257's FAIL stands
as published; it is a fact about conformity, not a verdict on the maps.
