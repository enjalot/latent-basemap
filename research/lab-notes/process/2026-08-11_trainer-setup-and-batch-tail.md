# 2026-08-11 — the trainer's setup interval, and why the poll fix moved the problem

**Machine:** GSV
**Round:** `basemap-100m/round-0251-2026-08-11.md` /
`basemap-100m/result-0251-2026-08-11.md`
**Assets:** `gsv:/data/latent-basemap/runs/round-0251/queue/artifacts/round0251-trainer-setup-and-batch-tail-v1/`

Detail behind the R0251 topic entry. Three things worth remembering past this
round.

## 1. The poll fix is correct and it relocated the binding interval

R0250 measured that the trainer made **two** abort reads per `fit()`, so a
training node's widest unobserved interval was its whole `fit()` wall. R0251 put
five reads into `basemap/pumap/parametric_umap/core.py` — at `fit()` entry, after
`_prepare_edge_list_training`, after `_init_model`, at the end of setup, and at
the top of the batch loop — as no-ops behind an `abort_poll` attribute that
defaults to `None`.

Measured on R0217's recipe at a 600-update rung, per-site widest gap:

| site | inside `fit()`? | widest gap (s) |
| --- | :---: | ---: |
| `R0251 node substrate opened` | no | `1.300640341010876` |
| `R0251 node sealed graph verified and loaded` | no | `0.4246401479933411` |
| `pumap.fit setup edge-list prepared` | yes | `0.11697225098032504` |
| `pumap.fit train batch` (first) | yes | `0.049893865012563765` |
| `pumap.fit setup model allocated` | yes | `0.02735177499311976` |
| `pumap.fit setup complete` | yes | `0.0007139899884350598` |
| `pumap.fit setup entered` | yes | `0.0005511909839697182` |
| `R0251 node training input constructed` | no | `0.00011436799750663340` |

The `fit()`-internal maximum went from `1.7304723429842852` s (un-polled setup)
to `0.11697225098032504` s — `14.79×`, `21.47×` of ceiling margin. The whole
stage's maximum barely moved (`1.7304723429842852 → 1.300640341010876` s) because
the binding term was never inside `fit()`.

**The binding term is `basemap/artifact_identity.py`'s
`expected_input_signature()`** — a sha256 of the sealed substrate, called by
`prompt_contract.verify_signature` in `_open_substrate`. Here that is
`3,072,000,128` B in `1.300640341010876` s = `2,361,913,613.7` B/s, i.e.
`0.517986695078673×` the registered `2.5109531834854018` s ceiling, leaving
`1.93×` margin against the pre-registered `2.0×`.

**Why this matters for 100M.** The cost is exactly linear in the substrate.
`100,000,000 × 384` fp32 is `153,600,000,000` B; at the same throughput that is
`65.03201434087654` s = `25.89933367479475×` the ceiling. Cold-cache read rate
may bind instead, which makes it an under-estimate. The loop is already chunked,
so the fix is one abort read between chunks — a change to
`basemap/artifact_identity.py`, which R0251 deliberately did not make (its
mandate limited trainer edits to `basemap/pumap/`, and the integrity hash is
neither trainer nor guard).

**Generalisable lesson.** Adding a poll never makes work faster; it converts
"the widest gap is the whole phase" into "the widest gap is the largest single
un-polled call". Whether that helps depends entirely on where the largest single
call is, so a poll fix must be paired with a per-site measurement or it is a
guess. R0250, its review and the R0251 round file all assumed the term was inside
`fit()`. It was not.

## 2. The per-batch tail is not extrapolable from a 90-second rung

The whole `10,000`-value per-batch gap series is sealed as
`tail-batch-gaps.npy`. Median `0.008745790488319471` s, min
`0.00821128097595647` s, max `0.05065599500085227` s (`0.0202×` the ceiling).

Fitting a generalised Pareto to exceedances over a pre-registered threshold
ladder gives wildly different answers:

| threshold quantile | exceedances | fitted `ξ` | return level at `4.02M` batches / ceiling | exponential (`ξ = 0`) reference / ceiling |
| ---: | ---: | ---: | ---: | ---: |
| `0.98` | `200` | `0.9368` | `0.7524307090510645` | `0.005903402564627659` |
| `0.99` | `100` | `1.0357` | `1.7149862631378587` | `0.007659921373738022` |
| `0.995` | `50` | `1.4988` | `65.23471535108952` | `0.01075875785594101` |

A spread of `86.69863492594678×` against a pre-registered identification limit of
`10×`, with a `400`-resample bootstrap CI on `ξ` of
`[0.5748604942625952, 1.4337412869483637]`. The `0.99` return level's own
bootstrap CI is `[0.0853, 221.1]` s. The distribution-free Clopper-Pearson bound
(zero exceedances in `10,000` batches) cannot exclude `1202.8677695816975`
expected exceedances at the target.

So the defensible statements are: the observed maximum over the batches actually
run; an exponential-tail reference of a few tenths of a percent of the ceiling;
and a distribution-free bound four orders of magnitude above it. **Anything
between is a choice of threshold, not a measurement.** The instrument for the
real answer is the gap series of the first multi-hour node itself, recorded the
way R0251 records it.

## 3. Method notes for whoever runs the next instrumented rung

- **Start the measured stage before the graph is verified and loaded.** R0250's
  arms started after, so the graph load — the dominant setup term at scale —
  never entered a measured interval.
- **`posix_fadvise(POSIX_FADV_DONTNEED)` is the only no-root way to get a second
  cold arm in one process, and it is advisory.** R0251 also called it with the
  graph *manifest* path (`6,679` B) rather than the `580,136,932` B edge npz, so
  its two setup arms were not genuinely cold; the measured setup is a lower bound
  on a cold one. Evict the substrate and the npz by their own paths next time.
- **CUDA context init is a one-time per-process cost and lands in whichever arm
  runs first.** Measure it separately: `0.0969408210075926` s here, small enough
  not to carry the comparison, but not zero.
- **Wrap the gate, do not replace it.** `AbortPollGate` keeps only `max_gap_s`
  and the site it followed. A separate recorder that forwards every read to the
  gate and keeps the whole series costs nothing, seals as an array, and lets a
  reviewer cross-check the gate's number against an instrument that is not the
  one review-0249-01 §B.1 defeated. It is corroboration, not a fix: the gate's
  `max_gap_s` is still a plain mutable attribute that `verdict()` reads.
- **Pass poll sites as module constants, not f-strings.** At `4M` batches a
  per-batch f-string is pure overhead; the instrument knows its own batch index.
