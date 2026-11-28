# Resumption note — the prompted-diverse U12 seed family (paused 2026-08-07)

**Machine:** GSV
**Status:** PAUSED by owner direction after seed 43, to switch to
`guides/plan-minilm-100m-v2.md`. Everything needed to resume is below; no
in-flight state, no partial artifact, nothing to clean up.
**Assets:** see the table under "What already exists".

Written so this can be picked up cold, months later, without re-deriving
anything. If you are resuming, read this file and `basemap-100m/README.md`, then
go straight to "How to resume".

---

## Where the work stopped, in one paragraph

The 12,474,331-row prompted-diverse U12 rung is **built and reviewed**: graph,
seed-42 map, seed-43 map, and a scored panel for each. What is *not* done is the
thing that would let anyone say whether the map is good: a **commensurate
quality gate**. The gate R0211 registered turned out to compare the multilingual
map against an English-only baseline, which confounds composition with scale, so
it was reported as failed-as-registered and explicitly disowned as a decision
rule. The replacement is a seed-family gate on the diverse population itself,
which needs at least three cells. Two exist. Seeds 44 and 45 finish it.

## What already exists (all reviewed and accepted)

| capability | round | artifact |
| --- | --- | --- |
| `jina-prompted-u12-ood-probe-pack-v2` | 0208 | `gsv:/data/latent-basemap/runs/round-0208/queue/artifacts/jina-prompted-u12-ood-probe-pack-v2/` — 999,880 rows, 49,494 corpus + 500 query per language, exactly training-disjoint under three identities |
| `jina-prompted-diverse-u12-fuzzy-k50-graph-v1` | 0209 | `gsv:/data/latent-basemap/runs/round-0209/queue-correction-1/artifacts/fuzzy-k50-graph-and-reference/` — **957,799,410 directed edges**, nprobe 64 mean@49 `0.971226` / p10 `0.918367` |
| `jina-prompted-diverse-u12-map-seed42-low-dose-v1` | 0210 | `gsv:/data/latent-basemap/runs/round-0210/queue-correction-1/artifacts/seed42-low-dose-train/` |
| (panel readout, seed 42) | 0211 | `gsv:/data/latent-basemap/runs/round-0211/queue-correction-2/artifacts/jina-prompted-diverse-u12-evaluation-panel-v1/` — released **no** capability; the registered gate failed and was disowned |
| `jina-prompted-diverse-u12-map-seed43-low-dose-v1` | 0212 | `gsv:/data/latent-basemap/runs/round-0212/queue-cap-corrected/artifacts/seed43-low-dose-train/` |
| `jina-prompted-diverse-u12-seed43-panel-readout-v1` | 0214 | `gsv:/data/latent-basemap/runs/round-0214/queue/artifacts/jina-prompted-diverse-u12-seed43-panel-readout-v1/` (review requested 2026-08-07, event 15952 — **confirm it accepted before consuming**) |

**Release carrying all the machinery:**
`36b1465b864d2254f4e2e973162cfc909a0f1ca5` on
`origin/basemap-100m/round-0208`.

## The measurement that should shape the gate

R0214 paired the two cells on the native panel. Same population, same sealed
graph, same dose, same evaluation code; only the random seed differs:

| native metric | seed 42 | seed 43 | relative difference |
| --- | ---: | ---: | ---: |
| ffr | 0.63770 | 0.63720 | **0.08%** |
| purity_fidelity_k1024 | 0.94950 | 0.95550 | **0.63%** |
| purity_fidelity_k256 | 0.95129 | 0.94500 | **0.66%** |
| projection_ffr | 0.59780 | 0.60440 | 1.10% |
| density_v2 | 0.17870 | 0.16030 | 10.30% |
| heldout_recall_at_10 | 0.00340 | 0.00180 | 47.06% |

**Design implication:** build the mean − 2σ gate on **FFR and the two purity
fidelities**. Density-v2 is already diagnostic-only program-wide, and held-out
recall@10 moves 47% on a base of `0.0034` — a low-count statistic where a
handful of neighbour hits swings the ratio. A gate including either would be
dominated by its own noise rather than by map quality.

This is **not** a variance estimate. n = 2 gives one difference, not a sigma.
Both R0212 and R0214 stamp `gate_registerable_here: false`.

## How to resume

Three rounds, roughly one hour of setup and **~8.1 GPU-h**.

**1 & 2 — seeds 44 and 45 (~4.02 GPU-h each, measured, not estimated).**
Near-copies of R0212. `diverse_train_config` already takes a `seed` argument
(defaulting to the existing constant, so older callers are untouched), so each
new seed is: copy `basemap/round0212_prompted_diverse_seed43.py` changing
`SEED`, `ROUND_ID`, `CAPABILITY`, and the schema strings; copy
`experiments/round0212_nodes.py` and `experiments/prepare_round0212_queue.py`
the same way; copy the test file, whose
`test_the_only_difference_from_r0210_is_the_seed` will verify the new cell is
byte-identical to seed 42 except the seed.

Both must reuse the **same sealed R0209 graph** — that is what makes the cells
comparable. `GRAPH_MANIFEST` in `experiments/prepare_round0210_queue.py` is the
single source of that path; do not repoint it.

Set the queue cap to `4.6`, not 8.0 — R0210 and R0212 both landed at ~4.02
GPU-h and a queue must not exceed its round's registered maximum.

**3 — score each new cell (~0.03 GPU-h each).** Copy R0214's pattern
(`basemap/round0214_seed43_panel.py` + `experiments/round0214_nodes.py`), which
reuses R0211's evaluation wholesale and rebinds only the round identity, the
sealed cell, and the decision. Keep the decision **descriptive** until the gate
round below.

**4 — register the gate (CPU only, no GPU).** With four cells, compute
mean − 2σ per metric on FFR and both purity fidelities, following the R0161 /
R0193 method already used for the English families. That round is the one that
registers a decisive gate, and it is the first round entitled to make a quality
claim about the diverse rung.

## Traps that already cost time here

- **Bind the queue that actually sealed.** R0209, R0210, R0211 and R0213 each
  have a failed or superseded first `queue/` and sealed their artifact in a
  dated `queue-correction-N/`. Pointing a prepare script at `queue/` binds a
  path that does not exist and fails only at launch.
  `tests/test_round0211_prompted_diverse_panel.py` has a guard for this.
- **The train receipt names the round that trained it.** R0214's prepare
  initially checked for round `0210` while pointing at the seed-43 artifact; the
  guard fired correctly. Assert both the round id *and* `training_seed`.
- **A later round consuming the R0173 probe pack** must compare the probe
  receipt against `LANGUAGE_RECEIPT_ROUND_ID`, not `ROUND_ID` (fixed in
  `experiments/round0169_nodes.py`).
- **The matched-2M reference convention string** must reproduce the accepted
  R0160 reference's stored `key_parts.convention.row_order` exactly, or
  `_resolve_reference` fails *after* the transform has been paid for. There is
  now a CPU test that catches it first.
- **`latent-labs` must be clean** or the autonomous reviewer refuses to run and
  silently blocks the whole program. See `logs/topics/infra.md` 2026-08-07.

## Open questions this work does not address

- **Is the diverse rung actually good?** Unanswerable until the gate above
  exists. Everything measured commensurately so far passes: no language
  collapses (19 languages span `0.5597`–`0.7108` against a `0.25357` floor), and
  held-out Polish beats the in-mix median and the R0132 raw control.
- **A composition-matched retention reference.** I proposed extending the R0132
  raw-diverse control from the OOD cells to the native panel, then checked: that
  control carries only three OOD recall numbers, no native panel metrics, and
  using it would also swap the embedding substrate. **That path does not work as
  sketched** — the seed family is the real answer.
- **h4096 × the 1.3743 dose** is still the one cell that would license a
  "capacity absorbs dose" claim; ~16–24 GPU-h. See
  `basemap-100m/result-0213-2026-08-07.md`.
- **Any dose below 0.6782** has never been probed and is cheap (~1.3 GPU-h for a
  first h2048 full-rung point).
