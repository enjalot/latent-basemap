# Campaign 2026-08-02 — density forensics, seed calibration, prompted pilot (owner-issued)

**Status:** COMPLETE. The bounded owner-issued campaign ran on 2026-08-02 and
has no remaining launch authority. It superseded the completed
`campaign-2026-08-01-bisection-and-universality.md` while active.
**Context:** `../guides/basemap-trajectory-review-2026-08-01.md` plus the
2026-08-01 campaign outcome (R0139–R0150 accepted, R0151/R0152 retired).

## Outcome update — 2026-08-02

All mandatory work is terminal and independently accepted as R0153–R0159.
Reviewed campaign GPU use, including preserved failed attempts and corrections,
was **7.67072378 GPU-h**.

- **Track E:** R0153 recovered density-v2 for the Track-A family and selected
  `density-restores-with-row-universe`. The three R0140 historical-row cells
  clear the unchanged `0.17589389755990817` floor while the accepted current-
  population references remain below it. This activated only the registered
  Track-F census; it did not change the floor or establish a unique cause.
- **Track F:** R0155 accepted the exact 12.5M historical-prefix/drop-only
  census and released R0156. R0156 is an accepted negative scale result:
  density-v2 is `0.17050250414058912`, below the unchanged floor, and FFR,
  k1024 purity, projection FFR, held-out recall@10, and FineWeb retention also
  fail their registered gates. Polish and in-mix median retention pass, but
  the combined selector is
  `historical-prefix-12p5m-quality-gate-fails`. The branch stops here; no full
  25M follow-up, rescue, registry promotion, or production claim is released.
- **Track G:** R0154 accepted raw seeds 44/45 and R0158 accepted drop-only
  seeds 44/45, each with exact 500k-update accounting and stable measured
  throughput near 107 updates/s. R0159 then accepted the CPU-only four-seed
  synthesis. Paired drop-minus-raw effects change sign across seeds on every
  metric, and the provisional raw-family rule clears 4/4 drop-only seeds on
  FFR, both purity metrics, projection FFR, and density-v2 but only 2/4 on
  OOD recall@10. The artifact is descriptive (`n=4`), `adopted:false`, and
  `decision_use:false`; it changes no margin or floor and does not reopen the
  closed scale branch.
- **Track H:** R0157 accepted the corrected, training-free native-prompted
  density recovery. The already reviewed seed-42/43 `Document: ` maps have
  density-v2 `0.22595273181746756` and `0.23093478907410503`. These are
  cross-universe context only, not a raw-floor gate, prompt-superiority claim,
  or production/SAE release.
- **Track I:** closed without rerun from the exact accepted R0147 and R0149
  eleven-probe panels, as preregistered in the correction below.
- **Track C:** deliberately descoped. Neither NUMAP nor aUMAP is installed or
  integrated in the dedicated execution environments, and the remaining safe
  window was shorter than the track's bounded dependency-prep plus GPU budget.
  Per the dependency-friction kill rule, no package was installed into an
  immutable checkout and no GPU time was spent.

The campaign therefore leaves the density floor unchanged, the 12.5M
historical-prefix rescue branch closed, and the R0159 margin table available
only as evidence for a later explicit owner decision. A new campaign and new
preregistered rounds are required for further launches.

### Operational observations

R0159 exposed two non-scientific reporting issues without compromising its
evidence. `roundreport` used the first draft commit as the issued-time upper
bound; Review 0159 recovered the canonical `status: issued` commit and records
the actual 0.0392-hour issue-to-terminal interval. Also, the automatic review
event first arrived while the result/topic-log commit was still dirty, then a
generic manual `request-review` event without exact result identity masked the
valid retry. Recovery re-enqueued the unchanged pushed result by exact path and
SHA-256. Until that CLI path is fixed, rely on the automatic exact-identity
result event and do not issue a generic manual review request.

Guidance, not launch authority: every experiment below is preregistered as a
normal numbered round (protocol v2.1). Fresh round numbers **≥ 0153**. This
campaign **explicitly authorizes** the two things R0150's closure reserved for
a later campaign: additional seed work on the raw/drop-only 2M arms (Track G)
and a redesigned 12.5M scale analogue (Track F, conditional, census-first).
It does **not** authorize changing any registered floor — floor recalibration
remains blocked by accepted R0134; Track G produces *evidence for an owner
decision*, nothing more.

## Why this campaign (three sentences)

The 08-01 campaign localized the functional regression to the **row universe**
(R0140: graph and trainer both ruled out) but then chased it through floors
where every verdict hinged on FFR within ±0.001–0.003 of 0.5598 across only two
seeds — inside plausible seed noise. Meanwhile **density-v2, the gate that
actually blocks the atlas, was never transcribed for a single Track-A cell**,
even though historical-vs-current density deltas (~0.205 vs ~0.156) are an
order of magnitude larger than every FFR delta the campaign argued over. This
campaign reads the density evidence first (CPU, free), scales the row-universe
fix only if density confirms it, and calibrates seed variance so the floors
stop deciding coin flips.

---

## Track E (P0, CPU-only, run FIRST) — density-v2 forensics on the Track-A cells

**E1 (~0 GPU-h).** One CPU-only round that recovers **density-v2** (and the
full diagnostic panel values) for all seven Track-A maps from their sealed
panels/coordinates: R0140 `current_graph_current_host`,
`historical_graph_current_host`, `historical_graph_device_reproduction`;
R0147 size-preserving; R0149 drop-only; R0150 seed-43 raw and seed-43
drop-only. Extract from the sealed panel JSONs if present; otherwise recompute
from the sealed coordinate arrays with the frozen density-v2 procedure and the
R0037 exact radii. Report each against the 0.17589389755990817 floor alongside
the historical (R0037 ≈ 0.205, R0038 ≈ 0.219) and current (R0115 0.1562,
R0117 0.1608) references. Follow the R0146 pattern: isolated CPU checkout,
no GPU lease, preregistered decision rule.

**Preregistered classification (drives the campaign branch):**
- `density-restores-with-row-universe` — historical-row cells (R0140 ×3) sit at
  or above the floor while current-population maps stay below → the density
  failure is row-universe-caused too → **Track F activates**.
- `density-does-not-restore` — historical-row cells still fail the floor →
  functional restoration and density failure have **different causes**; Track F
  stays closed; run Track G + H and flag the owner with the decomposition.
- Anything mixed → report per-cell, Track F stays closed, owner decides.

## Track F (P0, conditional on E1 `density-restores-with-row-universe`) — 12.5M row-policy scale analogue

**F1 census (CPU-only, ~0 GPU-h).** Per R0150's review requirement: a CPU-only
selection census for a 12.5M candidate built with **historical-style
corpus-ordered prefix selection** (per-corpus preserved R0087 order, exact-family
exclusions drop-only, no hash selection), proving it differs from R0132's
hash-selected `U12` (report Jaccard and shared-row count; U12 reference:
Jaccard 0.3336 / 6,243,347 shared vs the prefix set R0151 sketched). Publish
ordered-selection SHA and per-language row ranges before any GPU work.

**F2 train + panel (~2.5–3 GPU-h).** One seed-42 12.5M map on the F1 selection
(current release, host-weighted, fuzzy k50 graph per the current builder,
500k+ updates scaled per the registered dose rule). Quality panel = the
R0108/R0132 stack: density-v2 vs floor (the headline question), five functional
metrics, 19-language relative FFR, Polish OOD gate. Success is preregistered as
**density-v2 ≥ floor with functional floors non-inferior to the R0132 12.5M
arm**. Pass → this is the shippable-v1 candidate; register per the R0118
immutable pattern (no production claim without review). Fail → the row-universe
density hypothesis is falsified at scale; record and stop the branch.

## Track G (P1) — seed-variance calibration at 2M

The floors currently adjudicate differences smaller than plausible seed noise;
n=2 seeds cannot say whether drop-only "restoration" is real.

**G1 (~2.6 GPU-h).** Seeds 44 and 45 of the **raw control** (R0037 rows +
R0140 current graph, byte-exact reuse, no graph builds) — two 500k-update host
trains, full frozen panel each, density-v2 transcribed into the result (new
standing expectation: never omit it again).

**G2 (~2.6 GPU-h, only if the 12-hour window has room after F/H).** Seeds 44
and 45 of the **drop-only** arm (R0149 rows + graph).

**G3 (CPU-only).** With 4 raw seeds (42/43/44/45) and 2–4 drop-only seeds:
per-metric seed standard deviations, and a **proposed** noninferiority margin
per metric (e.g. mean − 2σ of the control family). Output is a proposal
artifact for the owner — explicitly NOT a floor change, which stays blocked.

## Track H (P1) — first native prompted-substrate pilot at 2M

The 20-language `Document: ` corpus is now complete (~25.8M rows incl. English
R0116/R0120). The negative prompt result so far (R0115/R0117) was **transfer**
(raw-trained map scoring prompted queries); a map **trained natively on
prompted embeddings** has never existed and is on the critical path to the
production atlas + SAE convergence.

**H1 (~2–2.5 GPU-h incl. graph).** Assemble a 2M English prompted training set
from the sealed R0116 artifacts (CPU staging, preserved order, exact-family
exclusions per current policy); build its fuzzy k50 graph; train one seed-42
2M map; score on a **prompted eval universe built exactly the R0037 way**
(same anchor/query/truth construction, prompted source). Report the same panel
plus density-v2. This is a quality *point*, not a contrast — preregister it as
diagnostic (no raw-vs-prompted superiority claim; the universes differ).

## Track I (filler, ~0.3 GPU-h) — universality panel on the restoration maps

Rerun the accepted R0142 11-probe panel (byte-exact probe embeddings already
sealed) against the R0149 drop-only map and one R0140 historical-row map.
Links the row-policy story to OOD retention; feeds the owner's publication
work. Cheap, training-free, launch in any gap.

## Track C (optional, unchanged) — NUMAP baseline

Same bounds and kill rule as the 08-01 campaign (≤2 h prep, ≤2 GPU-h, descope
on dependency friction). Still never run; lowest priority — only if everything
above is terminal and the window isn't spent.

## Scheduling for the 12 hours

Priority **E → F → G → H → I → C**; the GPU never idles on a CPU round or a
review wait.

1. Launch **E1** (CPU) immediately; concurrently prep **G1** so a GPU queue is
   ready the moment E1's branch is known.
2. E1 → `density-restores`: run **F1** (CPU) then **F2**; slot **G1** while
   F1/reviews land. E1 → `does-not-restore`: run **G1** then **H1**.
3. **H1** in the remaining window either way if ≥3 GPU-h remain; **I** in gaps;
   **G2/C** only with clear headroom.
4. Every result transcribes density-v2 for every scored cell from this point
   on — the 08-01 campaign's omission cost a day of ambiguity.

Standing rules restated: preregister before running; ≤8 GPU-h per queue; prep
wall ≤ max(25%, 10 min); CPU smoke before model-producing rounds; `roundreport`
for all mechanical sections; topic-log entry per round; preserve failed
attempts; owner pause or instruction wins. Bind prior evidence by exact
capability hash (R0140 `jina-2m-subsystem-bisection-v1`, R0149/R0150 decisions,
R0142 panel) — no claim may rest on a blocked capability (`unique-*-causality`,
`atlas-rescue`, floor changes, production/publishing).

## 2026-08-02 pre-issuance F2 clarification

This clarification was recorded before F2 issuance or any F2 graph/map
outcome. The phrase “fuzzy k50 graph per the current builder” in Track F2 is a
small-map carry-over and is corrected to the **scale-native symmetric fuzzy
k15 graph used by R0132**. R0132 measured 299,634,296 directed edges, 732,603
coverage-aligned updates, and 2.3137 total GPU-hours at 12.5M. Extrapolating
the accepted 2M k50 graph's 75.5 directed edges per row to 12.5M gives roughly
940M directed edges and about 2.3M updates: a materially longer experiment
that violates the stated 2.5–3 GPU-hour expectation and changes graph degree
and optimization dose in addition to population. K15 therefore preserves the
clean R0132 population contrast and the registered time bound; k50 would need
its own graph-degree/dose round.

The executable meaning of “functional floors non-inferior to the R0132 12.5M
arm” is also fixed before outcomes: require all five unchanged R0140 functional
floors on the exact common R0037 evaluation universe, density-v2 at or above
the unchanged R0108 floor, and at least 0.97 retention of the accepted 25M
control for FineWeb, Polish, and the 19-language median recall@50-of-high10.
R0132 native geometry is reported as a diagnostic, because its U12 population
and native evaluation universe are not commensurate with the F1 population's
fixed functional panel. This is the already tested R0152 selector design,
reactivated against the new R0153→R0155 evidence lineage; no threshold is fit
or changed here.

## 2026-08-02 pre-issuance H1 correction

This correction was recorded before any H1 issue, queue preparation, or new
prompted-map outcome. The Track-H premise is false: accepted R0115 and R0117
already trained maps natively on the `Document: ` embeddings at seeds 42 and
43. Each accepted arm used the exact 1,993,761-row shared prompt-union
representative population, its own prompted fuzzy-k50 graph, 500,000
successful updates, and matched prompted FineWeb/Polish evaluation. Review
0115 binds the seed-42 document model/score at
`64797056b90dba223a879cc51a2ccfd880d83c05aaa0864c57ea1ee6f8f21545` /
`6172f5e8f20fa232c997194e256027adae4cbea8593f60e20df67576aa100959`;
Review 0117 binds seed 43 at
`de175e408f9b8284459da7cfc0d7f18566b00744e502451d426939257805a896` /
`2e0aa2a171190199823409e4d83ebb1a20ee8984fbf6e2a8646219d724dc2357`.
R0116's English tranche explicitly reuses the same first two million R0114
rows, so restaging it would not create a new population treatment.

Therefore do **not** spend another ~2.5 GPU-hours rebuilding and retraining the
seed-42 prompted map. Replace H1 with a narrow, training-free evidence-recovery
round over the two accepted native prompted maps. Reuse the sealed R0113
document compact matrix and accepted R0115/R0117 coordinates; deterministically
construct a 10,000-anchor, exact-k15 prompted high-dimensional radius reference
using the R0037 seed/procedure, compute exact low-dimensional radii for both
seeds, and report the R0085/R0108 bootstrap and permuted-null diagnostics.
Transcribe the already accepted native functional and OOD panel values rather
than rerunning or reinterpreting them.

This recovery is diagnostic. The R0108 floor was calibrated on a different raw
FineWeb row and embedding universe, so comparison with `0.17589389755990817`
must be labelled cross-universe context and cannot pass/fail the prompted map,
alter the accepted two-seed prompt noninferiority verdict, release production
or SAE readiness, or change any floor. The only release is reproducible native
prompted density evidence. Any future raw-vs-prompted superiority claim needs a
separately preregistered commensurate contrast; no such contrast is authorized
here.

## 2026-08-02 pre-issuance Track-I closure

Track I is already satisfied by accepted evidence and must not be rerun. Review
0147 accepts the full eleven-probe R0142 universality panel for R0140's exact
`current_graph_current_host` historical-row seed-42 map, panel SHA-256
`57c409272e8d56bc239feb8d0fe7bd892b4132312e9e908de7ad9f69c91d4c31`.
Review 0149 accepts the same panel for the exact R0149 drop-only seed-42 map,
panel SHA-256
`b67f86f5e19c62147b0e580f3dd2a8236c77d73678c62f909d4fec6f8aba1e37`.
Both contain all eleven registered probes. These are precisely the two maps
named by Track I; R0150 additionally repeats the raw/drop comparison at seed
43. Treat Track I as terminal from reviewed lineage, preserve its diagnostic
interpretation, and spend no new GPU time on it.
