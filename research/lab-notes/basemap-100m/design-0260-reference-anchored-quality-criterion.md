# Design 0260 — a reference-anchored quality criterion (owner ruling §5, option 3)

**Status: REGISTERED DESIGN, NOT AN IMPLEMENTATION.** Nothing here is built,
fitted, or in force. It states what the criterion is, what evidence it needs
before it can be registered, what that evidence costs, and what would make the
design wrong. It is opened under the owner ruling of 2026-08-12
(`OWNER-DECISIONS-PENDING.md` §5), which adopted option 2 as the immediate
unblock and named option 3 as the actual target:

> In parallel, open **registered design work toward option 3**: a
> reference-anchored quality criterion scoring **deviation from ratio 1.0**, with
> its acceptable-deviation calibration defined on **same-universe evidence at more
> than one N**, in place **before the Phase 3 mid-scale gate family**; include
> **`ffr`'s scale-dependence** in that work — its PASS here is not quality
> evidence.

Written by the R0260 runner. It registers no floor and creates no capability.

---

## 1. The problem this criterion exists to solve

R0260 registered one-sided purity floors and R0257's three `6250k` maps passed
them. **That PASS is a weak statement and the round says so.** Concretely:

| granularity | 2M family (n = 29) | the three `6250k` maps | what the R0260 floor asks |
| --- | ---: | ---: | --- |
| `k256` raw ratio | `0.9885 – 1.0417` | `1.0982 – 1.1022` | `>= 0.9756474051324426` |
| `k1024` raw ratio | `0.6842 – 0.7419` | `0.8338 – 0.8427` | `>= 0.6690913806270514` |

Purity is `map_agreement / hi_D_agreement`, so **`1.0` is the map that agrees with
the high-D reference exactly**. Read against that anchor:

- at `k1024` the maps lose **~16%** of the reference's cluster-label agreement.
  They pass because the 2M family loses **~28%** and the floor is that family's
  lower tolerance bound. The bar cleared is *"not more lossy than the 2M family's
  worst tolerated cell"*.
- at `k256` the maps read **above `1.0`** — roughly 10% of *manufactured*
  separation, structure in 2D that the high-D reference does not have. The
  one-sided criterion is designed not to see this. It is published as a
  descriptive diagnostic precisely so it stays trackable, and **a criterion that
  cannot see it is not a quality criterion**.

Both defects — losing real structure, and inventing structure that is not there —
are deviations from `1.0`, in opposite directions. **A criterion anchored on the
high-D reference sees both. A criterion anchored on a family of 2M maps sees
neither, because the family itself is 28% lossy at `k1024`.**

## 2. The criterion, stated

For each purity granularity `k ∈ {256, 1024}`, define the **reference deviation**

```
D_k(map) = |log( purity_ratio_k(map) )|
```

and gate `D_k(map) <= T_k`, where `T_k` is a registered **acceptable deviation**.

Four properties, each load-bearing:

1. **Anchored on `1.0`, not on a family.** `D_k = 0` is exact agreement with the
   high-D reference. The 2M family becomes a *calibration artifact* — evidence
   about what deviation is achievable — rather than the judge. This is what the
   owner ruling means by "in place of" the conformity band.
2. **Symmetric in log space.** `ratio = 1.10` and `ratio = 1/1.10 = 0.909` are
   the same distance from faithful, which is arithmetically true and is the
   property the folded fidelity R0234 published *almost* had — folding maps them
   together but then reports the result as a one-sided floor, which reintroduces
   the direction blindness. `|log ratio|` keeps the magnitude and publishes the
   **signed** `log ratio` beside it, so over- and under-separation stay
   distinguishable in the record while being equally gated.
3. **`T_k` is a quality budget, not a tolerance bound on a family.** It answers
   *"how far from the high-D reference may a rung map be?"*, which is a question
   about the atlas, not about the spread of 2M seeds.
4. **It composes across rungs.** `D_k` has the same meaning at every `N` if and
   only if the metric it is built on is dimensionless in `N` — see §4.

## 3. Why the calibration must be multi-`N`, and why single-`N` is forbidden

The owner ruling requires the acceptable-deviation calibration to be defined on
**same-universe evidence at more than one `N`**. The reason is not conservatism;
it is that review-0257 had to settle the transfer question **by experiment**, and
a single-`N` calibration would reopen it.

R0257 asserted that holding purity `k` fixed across a `3.125×` change in `N`
might explain the breach. Review-0257 §C refuted it — from R0257's own artifact —
by showing the only quantity the confound can touch, `hi_D_agreement`, moved
`+1.80%` (`k256`) and `+0.96%` (`k1024`) against an `8.6–17.9%` displacement, and
then confirmed it with a matched-universe rescore whose control reproduced the
family denominator to four decimals. **That took a GPU arm and an outside
reviewer.** A `T_k` fitted at one `N` carries an unfalsified assumption of
exactly the shape that cost that arm.

So the registered calibration rule is:

> `T_k` may be registered only from measurements of `D_k` on the **same corpus
> mixture and the same treatment** at **at least two distinct `N`**, with the
> per-`N` values published and the `N`-dependence of `D_k` explicitly estimated
> and reported. If `D_k` is not statistically flat in `N` over the calibration
> rungs, `T_k` may not be registered as a constant — it must be registered as a
> function of `N` with its form stated in advance, or the criterion is not
> registered at all.

Two corollaries that must survive into any round that touches this:

- **The rung maps being judged are never in the calibration set.** This is the
  §3 family rule, restated for a criterion whose calibration artifact is no
  longer a "family". A map judged by `T_k` may not have contributed to `T_k`.
- **`T_k` is registered before the maps it judges exist**, with the same
  receipt-level ordering R0260 used (a registration node that binds no judged
  artifact, and an adjudication node that refuses to start before the seal).

## 4. `ffr`'s scale-dependence is part of this work, not adjacent to it

The ruling requires it, and the reason is that `ffr` is currently the panel's
**least** scale-invariant metric while being the one whose floor was carried
across a rung on a construction argument (review-0257 §D.3).

Measured facts, from review-0257 and R0257's sealed artifacts:

- `ffr = |true-hiD top-k_hit ∩ 2D top-k_frac| / k_hit` with `k_hit` **fixed at
  10** and `k_frac = 0.001·N`. It compares an absolute-count target set against a
  fixed-fraction containing set, so it is **not dimensionless in `N`**: as `N`
  grows, 10 true neighbours become an ever-smaller fraction and are easier to
  capture.
- Holding the map fixed and shrinking only the scoring universe `6.25M → 2M`
  moved `ffr` by `-0.0353` / `-0.0344` / `-0.0315` — **`4.34` to `4.86` family
  `MAD_n` on a pure change of scoring `N`**. Purity moved `0.40` (`k1024`) and
  `0.50` (`k256`) `MAD_n` on the same change.
- `ffr` also carries the **largest** family deviation of any metric on the
  `6250k` rung: `+10.17` to `+11.30` family `MAD_n`, against purity's `+6.14` to
  `+6.73`.

By contrast purity **is** dimensionless: `k_frac = ceil(0.001·N)` scales with `N`
exactly as cluster size does, so `frac · k_clust` is `0.256` and `1.024` at both
2M and 6.25M (review-0257 §C.2).

**Therefore `ffr` cannot enter a reference-anchored criterion in its current
form.** Three options, to be decided by the design round, not here:

| option | change | what it costs |
| --- | --- | --- |
| **A** | make `k_hit` a fraction of `N` too (`k_hit = ceil(f·N)`), restoring dimensionlessness | every `ffr` value in the program becomes incomparable to the new one; needs a rescore of the calibration rungs |
| **B** | keep `ffr` as published but register it **only as a descriptive diagnostic**, never a gate, until a dimensionless replacement exists | loses the only recall-style signal in the gated panel |
| **C** | register `ffr` with an explicit, measured `N`-correction fitted on the same multi-`N` evidence `T_k` uses | the correction is another quantity that must not be fitted on judged maps |

**Whichever is chosen, `ffr`'s current PASS at `6250k` is not evidence for the
maps' quality and must not be cited as such** — including by this document.

## 5. What evidence this needs, and what it costs

Minimum registrable evidence, all on the same corpus mixture and the R0217
treatment:

| item | what | why | cost |
| --- | --- | --- | ---: |
| **E1** | `D_256`, `D_1024` and `ffr` measured on ≥ 3 seeds at **two** rungs whose maps are *not* the maps to be judged | the multi-`N` rule; two rungs is the minimum that estimates an `N`-slope at all | 2 rungs × 3 seeds |
| **E2** | the **2M** end of E1 can reuse the sealed `n = 29` family — those 29 cells already carry `raw_purity_ratios` and were fitted on nothing that judges a rung | removes the larger half of the training cost | **0** (sealed) |
| **E3** | a second rung, trained fresh, at a rung the ladder is not qualifying — the natural candidate is a **`4M` interpolation rung**, chosen so it is neither 2M nor a ladder rung and therefore never a judged map | keeps the calibration set disjoint from the judged set at every future rung | 3 seeds × ~`0.25` GPU-h ≈ **`0.75` GPU-h**, plus a substrate + exact graph at 4M |
| **E4** | panel scoring of E3 on its own universe, plus a **matched-universe rescore** of both rungs at a common scoring `N`, so the `N`-slope of `D_k` is separated from the `N`-slope of the scoring protocol | this is review-0257's arm B, promoted from a post-hoc diagnostic to a registered instrument | ~`0.05` GPU-h |
| **E5** | the `ffr` decision of §4, measured rather than argued: whichever option is chosen, its `N`-slope must be re-measured on E1's two rungs after the change | closes the carry that review-0257 §D.3 found unearned | ~`0.02` GPU-h |

**Total new GPU: ≈ `0.8–1.0` GPU-h for the seeds and scoring, plus the 4M
substrate and exact k15 graph.** The graph is the real cost and is not estimated
here: at 6.25M the exact build is the dominant term in a rung, and a 4M build has
never been made on this box. **That estimate is the first thing the design round
must produce, and it is the number that decides whether E3 is affordable or
whether the second `N` should be a rung the ladder already owns.**

A cheaper variant exists and should be priced beside it: use **`6250k` itself**
as the second `N`, accepting that the three `6250k` maps then become calibration
cells and can never again be judged by `T_k`. That is legitimate — they have
already been judged twice — but it forecloses re-judging them and must be a
registered decision, not a convenience.

## 6. What would falsify this design

Stated in advance, so the design round can be wrong cheaply:

1. **`D_k` is not flat in `N`** across the calibration rungs and has no
   parsimonious form. Then a constant `T_k` is unregistrable and the criterion
   needs an explicit `N`-model, which two rungs cannot fit. **Consequence: the
   design needs a third `N` or is not registrable before the Phase 3 mid-scale
   gate family.**
2. **`D_k` at the achievable optimum is far from `0`.** If the *best* map any
   treatment produces sits at `D_1024 ≈ 0.18` (which is roughly where the
   `6250k` maps are, `|log 0.8338| = 0.1817`), then a `T_1024` tight enough to
   mean "faithful" fails everything, and one loose enough to pass anything is the
   conformity band again under a new name. **The design must report the
   achievable floor of `D_k` before proposing `T_k`, or it is proposing a number
   with no scale.**
3. **`hi_D_agreement` turns out to depend on the map.** The whole anchor rests on
   the denominator being a property of the universe, the centroids and `k_frac`.
   Review-0257 verified it is identical across all 29 family cells and across all
   three `6250k` maps. If a future rung breaks that, the ratio is not a
   reference-anchored quantity and the design collapses.
4. **Nothing connects `D_k` to a downstream use.** Review-0257 §L listed this as
   unverified and it remains so: *"the panel measures cluster-label agreement;
   nothing connects a `1.10` `k256` ratio to a worse map for any downstream
   use."* **A quality criterion that is not validated against any downstream
   consequence is a better-shaped conformity test, not a quality test.** The
   design round should name at least one downstream probe (retrieval on the 2D
   coordinates, label transfer, or the reserve-set `heldout_recall_at_10` R0233
   already built and R0257 declined to compute) and measure `D_k`'s correlation
   with it.

Item 4 is the most important and the least funded. It is the difference between
this criterion and the one it replaces.

## 7. Relationship to what is currently in force

- The **one-sided floors registered by R0260** stay in force until this criterion
  is registered. They are the immediate unblock the owner ruling adopted; this
  document is the target it named.
- The **retired two-sided bands** remain published as descriptive conformity
  diagnostics under `descriptive_only_never_a_gate`, including the `k256`
  above-reference drift. When `T_k` is registered, the `k256` drift becomes
  gated for the first time — **that is the single largest practical difference
  this design makes**, and it means the three `6250k` maps' `1.0982–1.1022` would
  face a criterion that can see them.
- **Timing.** The ruling requires this in place *before the Phase 3 mid-scale
  gate family*. If E3's graph cost makes that impossible, the honest move is to
  say so and put the choice back to the owner, not to register a single-`N`
  `T_k`.

## 8. Open, and not decided here

- The `ffr` option (§4 A/B/C).
- Whether the second calibration `N` is a fresh `4M` rung or the existing
  `6250k` maps, with the foreclosure that choice carries (§5).
- The functional form if `D_k` is not flat in `N` (§6.1).
- The downstream probe (§6.4).
- Whether `T_256` and `T_1024` are independent registrations or one budget with a
  granularity term.
