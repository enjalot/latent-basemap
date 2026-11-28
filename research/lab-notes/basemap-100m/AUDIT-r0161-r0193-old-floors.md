---
kind: audit
subject: "R0161 and R0193 sealed quality floors"
created_utc: "2026-08-11"
auditor: audit-agent
status: complete
gpu_hours: 0.00000000
audited_artifacts:
  - "gsv:/data/latent-basemap/runs/round-0161/queue/artifacts/jina-prompted-universe-quality-gates-v1/prompted-quality-gates.json"
  - "gsv:/data/latent-basemap/runs/round-0193/queue/artifacts/jina-mixed-english-2m-quality-gates-v1/mixed-quality-gates.json"
artifact_sha256:
  r0161: "32db652b6535ac09a69d90c380bcd4f17ce40e27d1a2dbb2c0438fe2b2051cbe"
  r0193: "18e5cb91b8296c3b17ae3f1423753290a0cc687e6db583ba509e6b49284d80f3"
artifacts_modified: false
---

# Audit — the R0161 and R0193 floors, before any of them judges a new map

This is an audit, not a protocol round. No round file was issued, no queue was
run, no capability was registered, no sealed artifact was modified (both gate
JSONs are mode `0444` and rehash to the SHA-256s in the frontmatter). It
discharges the standing item in `guides/plan-minilm-100m-v2.md`:

> **The R0161/R0193 audit must land before any old floor judges a new map.**
> Their identity bounds are `1.5` and `1.1547`, both below 2.0, so **neither has
> ever been able to fail its own cells**, and their measured false-alarm floors
> are **8.6–11.3%**. Capabilities already released under them are affected.

Where a sealed artifact and prose disagree, the artifact wins and the
disagreement is recorded as a finding. Every number below is either read from a
sealed JSON or computed by the two scripts described in
[Reproduction](#reproduction); all arithmetic is shown.

---

## 0. Headline

1. **Both identity bounds are confirmed.** `(4−1)/√4 = 1.5` and
   `(3−1)/√3 = 1.1547005384`, against `k = 2.0` in all twelve floors. **All
   twelve floors are vacuous on their own defining cells** — no defining cell
   could ever have failed, and every "all cells clear" either round reported is
   a theorem.
2. **They are *not* vacuous on held-out cells.** Analytically they detect a
   `−2σ` degradation `55.20%` (R0161) and `57.15%` (R0193) of the time. And it
   is not only theory: R0161's floors actually failed three held-out 8M maps, at
   `|z|` of `5.53` to `9.93` — magnitudes that survive even a properly
   calibrated `95/95` floor. **These floors discriminate. They are miscalibrated,
   not decorative.**
3. **The false-alarm rates re-derive, and the exact closed forms are slightly
   below the published Monte-Carlo ones:** `8.5793%` (R0161) and `11.2702%`
   (R0193) per metric, per commensurate new map. Judged as a whole panel of six
   metrics, a perfectly conforming new map fails somewhere with probability
   **`41.62%` (R0161) and `51.20%` (R0193)** under independence, and roughly
   `28–32%` / `36–46%` once the panel's positive correlation is allowed for.
4. **`density_v2` was gated, by both rounds and by five downstream artifacts —
   including the v0 release bundle that is now in the local registry.** Both
   sealed artifacts list it under `gates` with no descriptive marker and no
   role field.
5. **Review 0234's outstanding action — "audit every non-defining map either
   floor has failed" — is discharged, and it comes back clean.** Every map ever
   failed by either floor as a *gate* deserved it. R0161's failures blocked two
   8M capabilities (R0171, R0180) and all six of those checks survive a properly
   calibrated `95/95` floor at the same `n`. R0193 has never judged a map at all.
6. **The real downstream damage is not a wrong failure, it is a wrong pass:**
   `R0195`'s release proposal and `R0204`'s v0 release bundle both qualify the
   map on `all_four_seeds_pass_all_six_commensurate_gates: true`, where the four
   seeds are `42, 43, 44, 45` — *the exact four maps R0161 fitted its floors on*.
   That qualification is the identity, restated: twenty-four checks that could
   not have gone the other way. Neither round nor either review noticed, and
   R0205 registered the map locally on that basis. It is in the registry today.
7. **Recommendation: retire all twelve floors as gates**, and append a dated
   correction to `result-0195` / `result-0204` / `result-0205`. No floor
   qualifies for retain or retain-with-restated-`n`. Refit guidance is in §7.
8. **Phase 3 is unblocked by this audit** — with one caveat that is itself a
   finding: the Phase 3 plan text still specifies a **3–4 seed** mid-scale gate
   family, which would reproduce this exact defect. See §8.

---

## 1. What the sealed definitions actually say

Read, not assumed. Both artifacts carry the same shape.

| field | R0161 | R0193 |
| --- | --- | --- |
| capability | `jina-prompted-universe-quality-gates-v1` | `jina-mixed-english-2m-quality-gates-v1` |
| `formula` | `family mean - 2 * sample standard deviation (ddof=1)` | *(identical string)* |
| `n` | `4` | `3` |
| `seed_family` | `[42, 43, 44, 45]` | `[42, 43, 44]` |
| `multiplier` (per gate) | `2.0` | `2.0` |
| `sample_standard_deviation_ddof` | `1` | `1` |
| gated metrics | 6, all under `gates`, all `direction: higher-is-better` | 6, identical set |
| `population` | R0113/R0115 native `Document:`-prompted 1,993,761-row jina universe | R0187 composition-controlled mixed-English quarter jina universe |
| `identity_sha256` | `861b8c8a08837d98a4d5591abaf3d7aec4e414a72669c375055fec995b8b36d8` | `4299be3e2d1c6d24f4cc3494efea676e4149fae0ab2758d4d5d6c73217f905f5` |
| file mode / mtime (unchanged) | `-r--r--r--`, `2026-08-03 05:23:52 UTC` | `-r--r--r--`, `2026-08-06 05:37:00 UTC` |

So the form is exactly `floor = mean − k·s` with `k = 2.0`, `s` the ddof=1
sample SD. There is no clipping, no robustness term, no per-metric multiplier,
and — unlike every artifact from R0222 onward — **no `identity_bound_*`,
`max_abs_z`, or `floor_is_vacuous` field**. The instrument does not record
whether it can fail.

Both defining families trace to their sealed upstream artifacts: every one of
the 24 R0161 cell values appears in
`round-0160/…/prompted-seed-family.json` (`gate_registered: false`), and every
one of the 18 R0193 cell values appears in
`round-0192/…/quarter-seed-family.json`.

`~/code/workshop/bin/vacuouscheck` over the six release-commit Python sources
(`round0161_prompted_gate_registration.py`, `round0161_nodes.py`,
`round0193_mixed_gate_registration.py`, `round0193_nodes.py`, and both test
modules, extracted read-only via `git show` at `4109513…` and `289d478…`)
reports **`clean: no vacuous-check shapes in 6 file(s)`**. Both test modules
carry positive controls (`pytest.raises` fail-closed tests: 1 in R0161's, 4 in
R0193's). *The code is not the defect. The instrument's calibration is.*

`resultcheck 0161` and `resultcheck 0193` report **0 MISMATCH** each. R0193's
result carries one `[prose-only]` literal (its own output hash, expected for a
producing round) and its round file three unsourced short git SHAs; R0161's
result carries one `[carried]` hash and one unsourced node-wall figure. Nothing
material.

---

## 2. Finding 1 — the identity bound, per floor

For `n` values with sample SD `s` (ddof=1), the largest achievable standardised
deviation is bounded:

```
max |x_i − x̄| / s  ≤  (n − 1) / √n
```

A defining cell fails its own floor `x̄ − k·s` only if `(x̄ − x_i)/s > k`.
So if `k > (n−1)/√n`, **no defining cell can fail, for any data whatsoever**.

```
R0161:  (4 − 1)/√4 = 3 / 2.0000000000 = 1.5000000000   <  k = 2.0
R0193:  (3 − 1)/√3 = 2 / 1.7320508076 = 1.1547005384   <  k = 2.0
```

Confirmed, and confirmed *per floor* against the actual sealed cells. The
`worst-cell k` column is `(x̄ − min x_i)/s` — the multiplier that cell would
have needed to fail. Every entry is below `2.0`, as the identity requires.

**R0161 — n = 4, bound = 1.5000000000**

| floor | `k` | observed `max|z|` | worst-cell `k` | `k > bound`? | verdict on its own cells |
| --- | ---: | ---: | ---: | :---: | --- |
| `density_v2` | 2.0 | 1.0942171 | 1.0829943 | yes | **vacuous** |
| `ffr` | 2.0 | 1.1956386 | 1.1956386 | yes | **vacuous** |
| `heldout_recall_at_10` | 2.0 | 1.4202783 | 0.8061039 | yes | **vacuous** |
| `projection_ffr` | 2.0 | 1.1587579 | 1.1587579 | yes | **vacuous** |
| `purity_fidelity_k1024` | 2.0 | 0.9487443 | 0.8907762 | yes | **vacuous** |
| `purity_fidelity_k256` | 2.0 | 1.3124840 | 1.3124840 | yes | **vacuous** |

**R0193 — n = 3, bound = 1.1547005384**

| floor | `k` | observed `max|z|` | worst-cell `k` | `k > bound`? | verdict on its own cells |
| --- | ---: | ---: | ---: | :---: | --- |
| `density_v2` | 2.0 | 1.0746920 | 1.0746920 | yes | **vacuous** |
| `ffr` | 2.0 | 1.1052124 | 0.8422251 | yes | **vacuous** |
| `heldout_recall_at_10` | 2.0 | 1.1359744 | 0.7473516 | yes | **vacuous** |
| `projection_ffr` | 2.0 | 1.1024457 | 0.8486453 | yes | **vacuous** |
| `purity_fidelity_k1024` | 2.0 | 1.0707122 | 0.9097644 | yes | **vacuous** |
| `purity_fidelity_k256` | 2.0 | 1.1331446 | 0.7588937 | yes | **vacuous** |

**All twelve floors are vacuous on their defining cells.** The margin is not
close: `k = 2.0` is `1.33×` the bound at `n = 4` and `1.73×` at `n = 3`. The
plan's claim is refuted in no part and confirmed in every part.

Note the `n = 3` column is the more extreme case in a way the round number
hides: at `n = 3`, `max|z|` is pinned into `[1/√3, 2/√3] = [0.577, 1.155]` for
*any* three numbers. R0193's floors sit `73%` beyond the widest value the data
could ever produce.

### 2b. The same test applied to the floors retained alongside them

Requested for context, since these are the instruments that would actually
judge a MiniLM ladder map.

| capability | `n` | `k` | estimator | `(n−1)/√n` | vacuous on own cells? |
| --- | ---: | ---: | --- | ---: | --- |
| `minilm-mixed-2m-quality-gates-n8-v1` (R0222) | 8 | `2.0` | `mean − k·s` | `2.4748737342` | **no** — and seed 48 *did* fail `k256` |
| `minilm-mixed-2m-tolerance-gates-n8-v1` (R0225) | 8 | `3.1872935684` | `mean − k·s` | `2.4748737342` | **yes** — same defect class |
| `minilm-mixed-2m-robust-floors-n13-v1` (R0231) | 13 | `3.0` | `median − k·MAD_n` | `3.3282011774` (for `mean−k·s`) | no — R0231 seals `defining_cell_failure_witnesses` |
| `minilm-mixed-2m-calibrated-robust-floors-n13-v1` (R0234) | 13 | calibrated | `median − k·MAD_n` | — | no — MAD_n is attainable at any multiplier |

R0225's `n = 8 / k = 3.187` tolerance gate carries the *same* identity defect as
R0161 and R0193 and it is a **released** criterion under the joint rule. That
is already recorded in Review 0225 and in the plan; this audit re-confirms the
arithmetic (`7/√8 = 2.4748737342 < 3.1872935684`) and flags it because the joint
criteria rule means R0225's `ffr` floor and both purity bands still judge maps.
Its *pass* side is a theorem on its own eight cells. Its held-out side is not,
and unlike R0161/R0193 its multiplier is derived from a stated confidence, so
the finding here is narrower: **do not cite R0225's "0 failures at n = 8" as
evidence.** Nothing else about it is impeached by this audit.

---

## 3. Finding 2 — held-out power: the question that actually matters

The identity in §2 constrains only the cells the floor was fitted on. A floor
that cannot fail its own family can still be a perfectly good test of a
held-out map. This section answers whether these are.

### 3a. The analytic answer

Let the fitting family be `n` draws from `N(μ, σ²)` and let a new, independent
cell be `X ~ N(μ − δσ, σ²)`. Then `X − x̄ ~ N(−δσ, σ²(1 + 1/n))` and, since `s`
is independent of both,

```
(X − x̄) / (s · √(1 + 1/n))  ~  noncentral t,  df = n−1,  ncp = −δ/√(1+1/n)
```

so

```
P(fail) = P( X < x̄ − k·s ) = P( T'(n−1, −δ/√(1+1/n)) < −k/√(1+1/n) )
```

At `δ = 0` the noncentrality vanishes and this is the plain Student-t
false-alarm rate of §4. At `δ > 0` it is the detection power.

| | R0161 (`n=4`, `k=2`) | R0193 (`n=3`, `k=2`) |
| --- | ---: | ---: |
| `√(1 + 1/n)` | `1.1180339887` | `1.1547005384` |
| threshold `−k/√(1+1/n)` | `−1.7888543820` | `−1.7320508076` |
| false alarm, `δ = 0` | `8.5793%` | `11.2702%` |
| power at `−0.5σ` | `16.2052%` | `19.6461%` |
| power at `−1σ` | `27.1136%` | `30.7514%` |
| power at `−1.5σ` | `40.6287%` | `43.7180%` |
| **power at `−2σ`** | **`55.2035%`** | **`57.1459%`** |
| power at `−3σ` | `80.3470%` | `79.8941%` |
| power at `−4σ` | `94.0862%` | `92.9720%` |
| shift for 50% power | `1.8216σ` | `1.7326σ` |
| shift for 80% power | `2.9826σ` | `3.0058σ` |

Monte-Carlo cross-check, 2,000,000 independent (family, new cell) pairs, seed
`20260811`:

```
R0161  δ=0: 8.605550% ± 0.019831%   (analytic 8.579296%)
R0161  δ=2: 55.254650% ± 0.035160%  (analytic 55.203537%)
R0193  δ=0: 11.241200% ± 0.022336%  (analytic 11.270167%)
R0193  δ=2: 57.201850% ± 0.034987%  (analytic 57.145866%)
```

**Answer: they are not vacuous on new cells.** A floor with `55%` power against
a `−2σ` cell is a real test — for comparison, R0234's calibrated `n = 13`
robust family delivers `17.16%` at the same shift, and the `n = 13` sample-sd
one-sided `95/95` gate delivers `30.02%`.

That comparison is unfair and the unfairness is the point. A gate is used at a
false-alarm rate, not at a multiplier. Against the *oracle* test of the same
size (one that knows `μ` and `σ` exactly), R0161/R0193 give up about a quarter
of the available power:

| shift | R0161 power | oracle at `α = 8.5793%` | efficiency | R0193 power | oracle at `α = 11.2702%` | efficiency |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `−1σ` | `27.11%` | `35.68%` | `0.760` | `30.75%` | `41.59%` | `0.739` |
| `−2σ` | `55.20%` | `73.66%` | `0.749` | `57.15%` | `78.46%` | `0.728` |
| `−3σ` | `80.35%` | `94.88%` | `0.847` | `79.89%` | `96.31%` | `0.830` |

So: **real power, bought at an indefensible price in false alarms, and even
then only ~73–75% efficient.** That is the honest characterisation. "Decorative"
is wrong; "calibrated" is also wrong.

### 3b. The empirical answer — the maps these floors actually judged

R0161's floors were applied to real held-out maps. Five sealed
`scale-evaluation`-class artifacts carry its floor constants:

| round | cell | role in the artifact |
| --- | --- | --- |
| R0171 | 8M seed42, sharded-fp32-IVF | `decision/native_absolute_gates` — **gating** |
| R0180 | 8M seed42, dose-matched | `decision/native_absolute_gates` — **gating** |
| R0184 | 8M dose-midpoint | `decision/native_absolute_gates` — **gating** |
| R0211 | U12 diverse panel | `decision/native_absolute_cells`, `role: descriptive` |
| R0214 | U12 seed43 readout | `decision/descriptive_cells/native_absolute_cells`, `role: descriptive` |

Four of the six floors were applied (`heldout_recall_at_10` and
`projection_ffr` do not appear in these blocks). `z = (observed − x̄)/s` and
`p` is the probability a *conforming* new cell would score this low or lower,
i.e. `P(t_3 < z/√1.25)`:

| cell | metric | observed | floor | verdict | `z` | `p` |
| --- | --- | ---: | ---: | :---: | ---: | ---: |
| R0171 8M seed42 | `density_v2` | `0.0900` | `0.191344` | **FAIL** | `−9.582` | `1.7e−03` |
| R0171 8M seed42 | `ffr` | `0.6078` | `0.594504` | pass | `−1.144` | `1.9e−01` |
| R0171 8M seed42 | `purity_fidelity_k1024` | `0.9271` | `0.863797` | pass | `+0.446` | `6.4e−01` |
| R0171 8M seed42 | `purity_fidelity_k256` | `0.922084` | `0.954722` | **FAIL** | `−5.531` | `7.9e−03` |
| R0180 8M seed42 | `density_v2` | `0.0853` | `0.191344` | **FAIL** | `−9.934` | `1.5e−03` |
| R0180 8M seed42 | `ffr` | `0.6296` | `0.594504` | pass | `+0.259` | `5.8e−01` |
| R0180 8M seed42 | `purity_fidelity_k1024` | `0.9480` | `0.863797` | pass | `+1.254` | `8.3e−01` |
| R0180 8M seed42 | `purity_fidelity_k256` | `0.920217` | `0.954722` | **FAIL** | `−5.733` | `7.2e−03` |
| R0184 8M midpoint | `density_v2` | `0.1191` | `0.191344` | **FAIL** | `−7.405` | `3.5e−03` |
| R0184 8M midpoint | `ffr` | `0.6237` | `0.594504` | pass | `−0.121` | `4.6e−01` |
| R0184 8M midpoint | `purity_fidelity_k1024` | `0.9470` | `0.863797` | pass | `+1.215` | `8.2e−01` |
| R0184 8M midpoint | `purity_fidelity_k256` | `0.912992` | `0.954722` | **FAIL** | `−6.515` | `5.0e−03` |

**Six failures in twelve gated checks on three held-out maps.** Under the
null, `12 × 0.085793 = 1.03` failures would be expected. Six is not that, and
the pattern is not what false alarms produce: the *same two* metrics fail on
*all three* maps, at `|z|` between `5.53` and `9.93`.

Two of the three were consequential. R0171 sealed
`outcome: prompted-english-8m-fixed-dose-not-qualified` with
`capabilities_produced: []` — *"The metric selector is false, so the combined
runner selector is false and the sealed evaluation's `capabilities` array is
empty."* R0180 sealed `prompted-english-8m-dose-matched-not-qualified` on the
same two floors. Both reviews are `accepted` and both explicitly refuse the
dose-confound escape (Review 0171: *"The fixed-dose caveat is valid as
interpretation, not as a selector exception."*). R0184 failed the same two
floors but had preregistered `metric_gates_required_for_capability: false`, so
it passed as a diagnostic readout with the failures recorded and decoupled.

**So the floors blocked two 8M capabilities, and this audit finds both blocks
sound.** That is the strongest available evidence that the instrument is not
decorative on held-out cells.

The decisive check is what multiplier each failure would have needed to clear:

| cell | metric | `k` needed to clear | cleared by `95/95` `k = 5.1439`? |
| --- | --- | ---: | :---: |
| R0171 | `density_v2` | `9.5823` | no |
| R0171 | `purity_fidelity_k256` | `5.5312` | no (barely) |
| R0180 | `density_v2` | `9.9340` | no |
| R0180 | `purity_fidelity_k256` | `5.7332` | no |
| R0184 | `density_v2` | `7.4051` | no |
| R0184 | `purity_fidelity_k256` | `6.5149` | no |

**All six survive a properly calibrated one-sided `95/95` floor at the same
`n = 4`.** None of the six is attributable to the miscalibration. Review 0234's
recommendation to "audit every non-defining map either floor has failed" is
hereby discharged for R0161: *no map was wrongly failed by R0161's gating
applications.* The exposure Review 0234 correctly identified as real turned out,
on the actual evidence, not to have fired.

The descriptive applications are the counterexample that proves the hazard is
not hypothetical:

| cell | metric | observed | verdict | `k` needed | cleared by `95/95`? |
| --- | --- | ---: | :---: | ---: | :---: |
| R0211 U12 | `density_v2` | `0.1787` | fail | `2.9460` | **yes** |
| R0211 U12 | `purity_fidelity_k256` | `0.951294` | fail | `2.3709` | **yes** |
| R0214 U12 | `density_v2` | `0.1603` | fail | `4.3226` | **yes** |
| R0214 U12 | `purity_fidelity_k256` | `0.945001` | fail | `3.0517` | **yes** |

Four "failures", every one of which a calibrated floor at the same `n` would
have cleared. These were correctly held descriptive — R0211's artifact says so
explicitly (`reason: the R0207 memo forbids reusing FineWeb-only absolute floors
on the diverse population`) — but had they been gating, all four would have been
exactly the wrong-failure class. **The instrument's protection here came from a
commensurability rule, not from the instrument.**

### 3c. R0193 has never judged anything

An exhaustive scan of `/data/latent-basemap/runs/**/*.json` for all twelve floor
constants finds R0193's six values in only six files: its own artifact, and the
R0222 / R0225 / R0231 / R0234 precedent tables plus R0222's preflight — all of
them *citations of the number*, none an application to a map.

**R0193's floors have judged zero maps in their lifetime.** Their held-out power
is `57.15%` in theory and untested in fact. Retiring them costs nothing that has
ever been used.

---

## 4. Finding 3 — re-deriving the false-alarm floors

**What they are false alarms *of*.** Setting `δ = 0` in §3a: the probability
that **one metric** of **one map** that is genuinely drawn from the same
population as the defining family — same universe, same recipe, same panel, a
map with nothing wrong with it — nonetheless scores below the floor. It is a
per-metric, per-map Type-I rate. It is not a rate over seeds within the family
(that rate is exactly `0`, by §2), and it is not a per-round rate.

**At what `n`.** `n = 4` for R0161 and `n = 3` for R0193 — read from the
artifacts' own `n` field, matching `len(seed_family)` and the per-gate
`seed_order` in all twelve gates.

**R0193 has a closed form.** For `df = 2`, `P(t₂ ≤ t) = ½ + t / (2√(2 + t²))`.
With `t = −2/√(4/3) = −√3 = −1.7320508076`:

```
t² = 3,  2 + t² = 5,  √5 = 2.2360679775
P = 0.5 − 1.7320508076 / (2 × 2.2360679775)
  = 0.5 − 1.7320508076 / 4.4721359550
  = 0.5 − 0.3872983346
  = 0.1127016654  =  11.2702%
```

**R0161.** For `df = 3`, `P(t₃ ≤ t) = ½ + (1/π)[ arctan(x) + x/(1+x²) ]` with
`x = t/√3`. With `t = −2/√1.25 = −1.7888543820`, `x = −1.0327955590`,
`x² = 1.0666666667`:

```
arctan(−1.0327955590) = −0.8015254923
x/(1+x²) = −1.0327955590 / 2.0666666667 = −0.4997397545
sum = −1.3012652468 ;  /π = −0.4142035259
P = 0.5 − 0.4142035259 = 0.0857964741  =  8.5796%
```

(scipy's `t.cdf` gives `0.08579296`; the hand value differs in the 5th decimal
only from the truncated `arctan`.)

**Delivered confidence at `k = 2`** — the probability the floor lands at or
below the population's 5th percentile, i.e. what "95% content" confidence the
multiplier actually buys. `P(x̄ − k·s ≤ μ − z₀․₉₅σ) = P(T'(n−1, √n·z₀․₉₅) ≤ k√n)`:

```
R0161: ncp = √4 × 1.6448536270 = 3.2897072539, threshold 2 × √4 = 4.0000000000
       →  56.4906%
R0193: ncp = √3 × 1.6448536270 = 2.8489700529, threshold 2 × √3 = 3.4641016151
       →  51.8519%
```

The `95/95` multipliers that *would* deliver nominal confidence are
`t'(3, 3.2897…)₀․₉₅/√4 = 5.143874860989` and
`t'(2, 2.8490…)₀․₉₅/√3 = 7.655900133153` — `2.5719×` and `3.8280×` the
multiplier used.

### 4a. Sealed artifact vs published prose

| quantity | result-0234 claim | review-0234-01 (MC) | this audit (exact) | verdict |
| --- | ---: | ---: | ---: | --- |
| R0161 new-cell false-fail | `8.590%` | `8.5951%` | **`8.5793%`** | agrees within MC error |
| R0193 new-cell false-fail | `11.277%` | `11.2797%` | **`11.2702%`** | agrees within MC error |
| R0161 delivered confidence | `56.52%` | `56.470%` | **`56.4906%`** | agrees within MC error |
| R0193 delivered confidence | `51.90%` | `51.881%` | **`51.8519%`** | agrees within MC error |
| R0161 `95/95` `k` | `5.143874860989298` | same | `5.143874860989298` | **exact match** |
| R0193 `95/95` `k` | `7.655900133153338` | same | `7.655900133153338` | **exact match** |

The two tolerance factors were computed analytically upstream and match to
twelve significant figures. The four rate figures were estimated by simulation
and each sits `0.005–0.03` percentage points off the closed form — well inside
the `~0.03 pp` standard error of a 1–2M-family run. **No discrepancy.** The
plan's "`8.6–11.3%`" summary is accurate; the exact values are `8.5793%` and
`11.2702%` and this audit registers them so nobody has to re-simulate.

### 4b. Family-wise — how the panel would actually be used

Both panels have six metrics. A map is failed if **any** floor fails it, so the
per-map false-alarm rate compounds.

```
R0161, m = 6:  1 − (1 − 0.085793)⁶ = 1 − 0.914207⁶ = 1 − 0.583804 = 41.6196%
R0193, m = 6:  1 − (1 − 0.112702)⁶ = 1 − 0.887298⁶ = 1 − 0.487998 = 51.2002%
```

| panel size | R0161 FWER | R0193 FWER |
| ---: | ---: | ---: |
| 6 metrics (as sealed) | **`41.62%`** | **`51.20%`** |
| 5 metrics (`density_v2` dropped per standing rule) | `36.14%` | `45.00%` |
| 4 metrics (as R0171/R0180/R0184 actually applied them) | `30.15%` | — |

Independence is an upper bound: the metrics are positively correlated, and
positive dependence lowers the probability that *at least one* fires. Bounds are
therefore `[α, 1 − (1−α)^m]` — `[8.58%, 41.62%]` and `[11.27%, 51.20%]`. To put
a number in the middle, an equicorrelated Gaussian panel (400,000 simulated
maps, independent fitting families per metric):

| `ρ` | R0161 FWER (m=6) | R0193 FWER (m=6) |
| ---: | ---: | ---: |
| `0.0` | `41.64%` | `51.14%` |
| `0.3` | `37.12%` | `45.88%` |
| `0.6` | `32.42%` | `40.66%` |
| `0.9` | `27.60%` | `35.71%` |

The sealed cells themselves give an indicative between-metric correlation of
`r̄ = +0.819` (R0161, `df = 2`) and `r̄ = +0.266` (R0193, `df = 1`). Those are
far too few degrees of freedom to be estimates and are quoted as orientation
only — but they put R0161 near the `ρ ≈ 0.8` row and R0193 nearer `ρ ≈ 0.3`.

**Working figures: roughly `28–32%` for R0161's six-metric panel and `36–46%`
for R0193's.** Between a quarter and a half of perfectly good maps would be
failed somewhere by the panel. Review 0234's sharpening — *"a non-defining map
failing either floor is more likely to be a false alarm than a finding"* — is
the right prior in general. §3b is the specific case where the prior loses to
the evidence: `|z| ≈ 5.5–9.9` is not a `30%` coin flip.

---

## 5. Finding 4 — `density_v2` was gated, including into a release

The standing rule (owner directive, 2026-08-10):

> **`density_v2` stays descriptive-only.** One anchor of 4,000 (row `1449227`,
> 1,377 duplicate coordinates, `r_hd == 0`) supplies ~two-thirds of its value;
> dropping it leaves cell ranking correlated at Pearson −0.047.

**Do the two rounds treat it as gating? Yes, both, unreservedly.** In each
sealed artifact `density_v2` sits under the top-level `gates` object alongside
the other five, with `direction: "higher-is-better"`, its own `floor`,
`multiplier: 2.0`, and no descriptive marker, no role field, and no caveat
anywhere in the JSON. R0161's `decision` block says the gates apply to "future
commensurate `Document:`-prompted maps"; R0193's says "future byte-commensurate
maps of the R0187 mixed-English quarter universe". Neither carves out
`density_v2`.

For contrast, the later MiniLM artifacts do carve it out explicitly: R0222 has
`density_v2_role`; R0231 has `descriptive_metrics: ["density_v2"]`,
`gated_metrics: ["ffr", "purity_fidelity_k256", "purity_fidelity_k1024"]`, and a
`density_v2_defect` string that ends *"Floors are computed for it here and may
not be used to fail a map until the anchor set excludes degenerate `r_hd == 0`
rows and the metric is re-registered from a fresh family (Review 0225)."*

**Has anything downstream consumed a `density_v2` floor as if it were a gate?
Yes — five sealed artifacts, and two of them are the v0 release.**

> **Correction, 2026-08-11.** This line originally read "four sealed artifacts,
> and one of them is a release", disagreeing with the table immediately below
> it, which lists five gating consumers (R0171, R0180, R0184, R0195, R0204) of
> which two are release documents. The table is right and the prose was wrong.
> Recorded rather than silently amended because this audit's own finding is that
> prose drifting from sealed artifacts is how these defects survive review.

| artifact | how `density_v2` appears | consequence |
| --- | --- | --- |
| `round-0171/…/scale-evaluation.json` | `decision/native_absolute_gates/density_v2/passed = False` | gating |
| `round-0180/…/scale-evaluation.json` | `decision/native_absolute_gates/density_v2/passed = False` | gating |
| `round-0184/…/scale-evaluation.json` | `decision/native_absolute_gates/density_v2/passed = False` | gating |
| `round-0195/…/release-proposal.json` | `qualification/cells/<seed>/metrics/density_v2/pass = true`, feeding `all_four_seeds_pass_all_six_commensurate_gates: true` | **gating, into a v0 release proposal** |
| `round-0204/…/release-bundle.json` | `qualification/per_seed_gate_table/<seed>/metrics/density_v2/pass = true`, same aggregate | **gating, into the v0 release bundle** |
| `round-0190/…/three-seed-boundary-synthesis.json` | `descriptive_pass`, `role: descriptive-only` | correctly descriptive |
| `round-0211`, `round-0214` scale evaluations | `role: descriptive` | correctly descriptive |

Two mitigations and one aggravation:

- **Mitigation (chronology).** R0171/0180/0184 ran 2026-08-03/04 and R0195/0204
  on 2026-08-05/06; the `density_v2` defect was not measured until R0225 on
  2026-08-08. These are not rule violations, they are pre-rule exposure.
- **Mitigation (direction).** All three gating `density_v2` failures are at
  `|z| ≥ 7.4` and would survive the `95/95` calibration (§3b). Even a
  descriptive-only `density_v2` would not have changed the R0171/0180/0184
  narrative, because `purity_fidelity_k256` failed independently on all three.
- **Aggravation.** The R0225 defect is measured on the **MiniLM** anchor set —
  substrate row `1449227`, anchor index `2846`. Whether the same degenerate-anchor
  pathology exists in the **jina** panels that produced R0161's `0.20–0.23` and
  R0193's `0.19–0.21` values **has never been measured**. The standing rule is
  written unqualified, so it governs; but the evidence behind it is
  cross-universe. See §9.

---

## 6. Finding 5 — the v0 release was qualified by the identity

This is the most consequential downstream item and it is a *pass*, not a fail.

`round-0195/…/release-proposal.json` and `round-0204/…/release-bundle.json`
both carry:

```json
"qualification": { "all_four_seeds_pass_all_six_commensurate_gates": true, ... }
```

with per-seed tables for seeds `42, 43, 44, 45`. Comparing the sealed observed
values against R0161's sealed `values` arrays:

| seed | `density_v2` in R0195/R0204 | `density_v2` in R0161's fitting family |
| ---: | ---: | ---: |
| 42 | `0.2327` | `0.2327` |
| 43 | `0.2255` | `0.2255` |
| 44 | `0.2105` | `0.2105` |
| 45 | `0.2036` | `0.2036` |

Identical, across all six metrics and all four seeds. **The qualification cells
and the fitting cells are the same four maps.** By §2 the result
`all_four_seeds_pass_all_six_commensurate_gates: true` was fixed before any map
was evaluated: `24` checks, `24` passes, `0` of which could have gone the other
way. The release's quality qualification carries no information.

This is exactly the trap Review 0234 named at smaller scale in R0234's own
`registered_floors` field, and it is the concrete answer to "who was hurt by the
identity". Not a wrongly-failed stranger — a wrongly-*passed* release.

**Neither round nor either review noticed.** `result-0195`, `review-0195`,
`result-0204`, `review-0204`, `result-0205`, and `review-0205` contain no
occurrence of *circular*, *defining cell*, *fitted on*, or *theorem*, and none
of the three reviews' `blocks:` lists carries an R0161-validity entry. Review
0195 states the two provenances side by side and still certifies the check as
independent:

> The selector arithmetic closes independently. For each seed, the observed
> values are copied from the accepted R0160 family artifact and the floors are
> copied from accepted R0161.

Those two artifacts are the same four maps. Copying a number from the family and
comparing it to a floor computed from that family is not independent arithmetic;
it is the identity of §2. Review 0204's contract matrix repeats the pattern
(*"4 seeds, 6 metrics each, all 24 `pass:true`"*).

**The exposure is live, not historical.** R0205 (`accepted`,
`outcome: fineweb-2m-v0-registered-locally`) performed the registry mutation:
it copied the canonical seed-42 coordinates byte-for-byte into a registry-owned
chunk, minted an immutable snapshot
(`gsv:/data/latent-basemap/registry-history/maps-20260806T180248Z-03f4cfc01020.json`),
refreshed the mutable registry, and published the provenance/metrics page at
`http://gsv.local:8800/basemap-maps/round-0205/`. So a map whose sole absolute
quality qualification is a 24-cell table that could not have failed is **in the
local map registry today, with a published metrics page**.

Two things bound the damage. The entry carries `production_ready: false` and
`universal_ood_ready: false`, and Hugging Face upload and external publication
were blocked at every step (`claim:huggingface-upload-from-r0204`,
`claim:huggingface-upload-from-r0205`, `claim:external-publication-from-r0205`).
And the limiting evidence the reviews actually leaned on was OOD, not the
floors — canonical seed 42 carries **7 of 11 named OOD failures**, which is
recorded in the bundle and the registry entry.

This is a scope finding about the v0 release's *evidence*, not a claim that the
v0 map is bad. Its retention, OOD, and stability evidence live in other artifacts
and are untouched by this audit. What is impeached is one specific sentence: that
the v0 candidate *cleared six absolute quality gates*. It did not clear them; it
defined them.

---

## 7. Recommendations, per floor

The program's standing minimum is `n ≥ 16`, with `~29` for real power
(Review 0222-01, Review 0225-01, R0234 §H). Both rounds are at `n = 3` and
`n = 4`. Raising `k` cannot fix this and lowering it makes the false alarms
worse: at `n = 4` even the `95/95` multiplier `k = 5.1439` delivers only
`11.05%` power at `−2σ` (size `0.97%`). **The bottleneck is `n`, not `k`.**

| `n` | `k=2` size | `k=2` power@`−2σ` | `k` for `α=1%` | power there | `95/95` `k` | its size | its power |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | `11.27%` | `57.15%` | `8.0420` | `7.63%` | `7.6559` | `1.10%` | `8.35%` |
| 4 | `8.58%` | `55.20%` | `5.0767` | `11.40%` | `5.1439` | `0.97%` | `11.05%` |
| 8 | `5.07%` | `52.53%` | `3.1798` | `21.55%` | `3.1873` | `0.99%` | `21.41%` |
| 13 | `3.90%` | `51.54%` | `2.7822` | `27.03%` | `2.6705` | `1.22%` | `30.02%` |
| **16** | `3.57%` | `51.25%` | **`2.6826`** | **`28.83%`** | `2.5237` | `1.36%` | `33.51%` |
| 20 | `3.29%` | `51.00%` | `2.6022` | `30.43%` | `2.3960` | `1.52%` | `37.00%` |
| **29** | `2.96%` | `50.69%` | **`2.5093`** | **`32.48%`** | `2.2324` | `1.83%` | `42.07%` |
| 40 | `2.77%` | `50.50%` | `2.4560` | `33.76%` | `2.1255` | `2.12%` | `45.73%` |

Note what the first two columns say: `k = 2` is **not** a `2.3%` instrument at
any finite `n` — it asymptotes there, but is `8.6%` at `n = 4` and still `3.6%`
at `n = 16`. **Refitting at higher `n` without also calibrating the multiplier
reproduces the defect in milder form.** Any refit must fix `n` *and* pin the
multiplier to a stated per-metric size.

At a `1%` per-metric size the panel behaves: `1 − 0.99⁴ = 3.94%` on four metrics,
`1 − 0.99⁶ = 5.85%` on six — versus today's `30–52%`.

### Per-floor verdict

**R0161 — `jina-prompted-universe-quality-gates-v1` (`n = 4`)**

| floor | ever gated a held-out map? | verdict | note |
| --- | --- | --- | --- |
| `density_v2` | yes (R0171/0180/0184 + the v0 release qualification) | **RETIRE** | standing rule makes it descriptive-only regardless of `n`; do not refit until the anchor set excludes degenerate `r_hd == 0` rows and the jina panel is checked for the same pathology |
| `ffr` | yes, 3 maps, 0 failures | **RETIRE as a gate; refit** | at `n ≥ 16`, ideally `29`, on a robust scale with `k` calibrated to a stated size (≤1%) |
| `purity_fidelity_k256` | yes, 3 maps, 3 failures — all sound | **RETIRE as a gate; refit two-sidedly** | it is folded about 1.0, which manufactures significance and cannot distinguish over- from under-separation (Review 0222/0225). Refit as an unfolded log-ratio band, `n ≥ 16` |
| `purity_fidelity_k1024` | yes, 3 maps, 0 failures | **RETIRE as a gate; refit two-sidedly** | same as `k256` |
| `projection_ffr` | no | **RETIRE** | never gated anything; unavailable on the MiniLM ladder universe without a held-out projection reserve |
| `heldout_recall_at_10` | no | **RETIRE** | same; also needs a projection reserve Phase 1 never built |

**R0193 — `jina-mixed-english-2m-quality-gates-v1` (`n = 3`)**

All six floors: **RETIRE.** They have judged zero maps (§3c), their identity
margin is the worst in the program (`k/bound = 1.73`), and their family-wise
false-alarm rate is `51.20%`. There is nothing to preserve and no consumer to
disrupt. If the mixed-English quarter universe is revisited, register from
scratch at `n ≥ 16`.

**One non-floor action, and it is the only thing here that touches a shipped
artifact.** `result-0195`, `result-0204`, and `result-0205` each assert that the
v0 candidate cleared six absolute quality gates, and none of them or their
reviews records that the qualification was the identity (§6). Per the standing
rule *"do not rewrite a result after a review has bound it"*, the fix is a
**dated correction appended** to each of those three results (and, if the
registry entry's metrics page repeats the claim, a note there), stating that the
four qualifying seeds are R0161's four fitting cells and that the 24 checks were
arithmetically incapable of failing. This does not require de-registering the
map; `production_ready: false` and the 7-of-11 OOD failures already carry the
real limits.

**Not recommended for any floor: `retain`, or `retain-with-restated-n`.**
Restating `n` next to a floor is the right *documentation* fix and should be
done, but it does not make an `8.6%`/`11.3%`-per-metric instrument usable, and
neither round's universe (jina) is commensurate with the MiniLM ladder anyway.

**Concrete refit specification, if either universe is revisited:** `n ≥ 16`
seeds (target `29`); `median − k·MAD_n` per R0231/R0234's selection; `k`
calibrated by Gaussian-null simulation to a per-metric new-cell false-fail
of `≤ 1%` (`k ≈ 2.68` at `n = 16`, `≈ 2.51` at `n = 29` for `mean − k·s`;
recompute for `MAD_n`); purity metrics as two-sided unfolded log-ratio bands;
`density_v2` descriptive-only; and the artifact must seal `n`, the identity
bound, `max_abs_z`, and a `floor_is_vacuous` flag the way R0222 onward do.

---

## 8. Is Phase 3 unblocked?

**Yes, by this audit.** The standing rule was that the audit lands before any
old floor judges a new map; it has landed, and its operative conclusion is that
neither R0161's nor R0193's floors may judge a ladder map. Three independent
reasons, any one sufficient:

1. **Recommendation.** All twelve are retired as gates (§7).
2. **Nothing is queued that would use them.** A sweep of every
   `basemap-100m/` round, result, and review dated after 2026-08-08 finds no
   round that applies, or plans to apply, either capability to a new map. Every
   post-08-08 appearance is a read-only forensic citation in the R0225 / R0231 /
   R0234 precedent tables, and all three recommend re-registration before either
   floor judges anything again. The `precedents_not_modified: true` /
   `modified_by_this_round: false` flags in those artifacts are confirmed here by
   independent rehash: both gate JSONs are mode `0444`, mtimes
   `2026-08-03 05:23:52` and `2026-08-06 05:37:00`, and rehash to the frontmatter
   SHA-256s.
3. **Commensurability, already sealed.** Both artifacts scope themselves to
   jina universes. R0193's `does_not_apply_to` names "FineWeb-only, raw,
   differently composed, differently prompted, or differently evaluated maps";
   R0161's names "retired raw row-policy or raw-universe maps" and restricts
   application to "future commensurate `Document:`-prompted maps". The Phase 2/3
   ladder is **MiniLM**, a different embedding model, substrate, and panel. The
   instruments that would judge a ladder map are the MiniLM lineage —
   R0222 → R0225 → R0231 → R0234 — none of which is audited here beyond §2b.

**One forward-looking finding, and it is not cosmetic.** The Phase 3 section of
`guides/plan-minilm-100m-v2.md` still reads:

> - Seed family (3–4 seeds) at 25M for the mid-scale gate family; 2 seeds at
>   100M for stability numbers (Procrustes/anchor-overlap).

A **3–4 seed** gate family is `n = 3` or `n = 4` — precisely the configuration
this audit condemns, with identity bounds `1.1547` and `1.5000` and per-metric
false alarms of `11.27%` and `8.58%`. Building the Phase 3 mid-scale gate family
at that `n` would reproduce R0193 and R0161 exactly, one rung higher and at
`25M`-per-seed cost. The `n ≥ 16` binding directive elsewhere in the same
document contradicts this line. **The Phase 3 seed-family line must be raised to
`n ≥ 16` (target `29`) before the mid-scale gate family is commissioned, or the
mid-scale family must be registered as descriptive-only.** Three or four seeds
at 25M are fine as *stability* evidence; they cannot found a gate.

Nothing else in Phase 3 is blocked by this audit.

---

## 9. What this audit could not determine

- **Whether the `density_v2` anchor defect reproduces on the jina panels.** The
  measured defect (Review 0225, R0231's `density_v2_defect`) is a specific
  MiniLM substrate row, `1449227` / anchor index `2846`, one of 4,000. The jina
  universes have different substrates and different anchor sets, and their
  `density_v2` levels differ by roughly `2×` from MiniLM's (`0.19–0.23` against
  `0.44`), which is consistent with either a different anchor composition or a
  genuinely different geometry. Settling it needs a per-anchor recomputation on
  a jina map — cheap, but it is a measurement, not arithmetic, and out of scope
  here. Until then the unqualified standing rule governs.
- **The true between-metric correlation of either panel.** `df = 2` and `df = 1`
  cannot estimate a `6 × 6` correlation matrix. The family-wise figures are
  therefore given as a bracket `[α, 1−(1−α)^m]` with a simulated middle, not as a
  point estimate. Getting the real number requires the same larger seed family
  that a refit needs anyway.
- **Whether any map outside the sealed run tree was judged by these floors.**
  The scan covers `/data/latent-basemap/runs/**/*.json` for all twelve floor
  constants and the `basemap-100m/` markdown corpus. A judgement made only in
  prose, with no artifact and no floor constant transcribed, would not be found.
- **The soundness of the MiniLM lineage (R0222/R0225/R0231/R0234) beyond §2b.**
  Their identity arithmetic is checked here; their calibration, estimator
  selection, and the `partial` verdicts against all four reviews are not this
  audit's subject.

---

## 10. Reproduction

Two CPU-only scripts, no GPU, run under
`/home/enjalot/code/latent-basemap-cpu-run/.venv/bin/python` (scipy 1.17.1,
numpy 2.4.4) with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=`. They read
only the two sealed gate JSONs and hard-code the held-out observations
transcribed from the five sealed `scale-evaluation`-class artifacts named in
§3b. Every number in §2, §3, §4, and §7 comes from them.

- Identity bounds per floor, held-out size/power via Student's and noncentral
  `t`, a 2M-family Monte-Carlo cross-check, delivered confidence, the `95/95`
  factors, and the family-wise tables.
- Held-out empirical table, the `k`-needed-to-clear columns, and the refit
  size/power grid.

Key formulas, stated so a reader can re-derive without the code:

```
identity bound        max|x_i − x̄|/s ≤ (n−1)/√n
new-cell failure      P = P( T'(n−1, −δ/√(1+1/n)) < −k/√(1+1/n) ),  δ = shift in σ
false alarm           the δ = 0 case, a central t_{n−1}
delivered confidence  P( T'(n−1, √n·z_P) ≤ k√n )
95/95 factor          k = t'_{n−1, √n·z_0.95}(0.95) / √n
family-wise (indep)   1 − (1 − α)^m
```

Verification tooling run: `~/code/workshop/bin/resultcheck 0161` and `0193`
(0 MISMATCH each); `~/code/workshop/bin/vacuouscheck` over the six
release-commit gate sources (`clean`). Scratch files were written to a session
scratchpad outside `/data` and removed; `/data` usage was unchanged by this
audit.
