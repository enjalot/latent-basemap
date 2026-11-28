# Design: slim-runner ≥8M scale-performance admission (pre-registration)

**Status: approved by delegate, 2026-08-17 (approach B, with the wall-budget arithmetic fix
and the enforced consumption-side refusal below). Pre-registered BEFORE code.**

## The gap

`basemap/panel_v2.py::_require_score_panel_scale_admission` hard-raises for any `score_panel`
at ≥8,000,000 rows unless given a `scale_admission` backed by a **round0005 scale-performance
certificate**. That certificate's live (v3) validator requires a completed **retired-v1 Round
0005 production-CONTROLLER run** (round0005 queue manifest + `basemap.run_controller` terminal
"passed" + checkpoint journal + gate-authority receipt + four GPU jobs on a **2M jina golden
testbed**). The slim-runner round program deliberately dropped controller/gate-preparation, and
never ported a ≥8M admission — every prior slim panel was ≤2M. R0267's 50M panel is the first
≥8M slim panel; 100M will be the second. Satisfying the v1 path means reactivating a retired
protocol and regenerating a **jina** golden testbed to certify **MiniLM** scorer performance —
a per-release tangential tax whose evidence is a *proxy* (another substrate's benchmark).

## What is certified, and what is NOT

The guard certifies an **operational** property: the scorer's wall/peak-memory behaviour at
scale does not blow up (lost byte-caps / tile blowups). It is **not** a scientific criterion.
This mechanism changes **no** pre-registered R0267 gate value — collapse seed-mean band,
per-seed backstop, fog/FFR/purity, decision/no-straddle/3-seed rules — all stand
character-for-character, bound from sealed artifacts at gate time (per the 2026-08-15 pre-reg +
its 2026-08-17 addendum). This design governs only whether the panel MAY run at scale.

## The slim admission — evidence (equivalent-or-better than v1)

A slim scale-performance certificate for release R and substrate S at scale N is accepted iff:

- **(i) Measured `score_panel` pass at the target scale on the round's OWN substrate under the
  round's `release_sha`.** Sealed receipts for **wall time**, **peak host RSS**, and **peak
  VRAM**, each checked ≤ a pre-registered budget (below). This measures the ACTUAL scorer on
  the ACTUAL substrate at the ACTUAL release — strictly better evidence for the certified
  property than v1's foreign 2M golden-testbed proxy.
- **(ii) ≥4× synthetic regression check** — reuse the existing `run_synthetic_regression`
  fixture machinery unchanged (baseline vs a ≥4×-slowed injection; catches lost byte-caps
  independent of absolute scale).
- **(iii) Release-preflight binding** — `release_sha` equality (cert R == checkout R ==
  round release) + environment capture (manifest/freeze/python), via the existing
  `basemap/release_preflight.py`.
- **(iv) Digest-bound queue input** — the assembled admission dict is sealed by sha256 and
  bound as a `score_panel`-node input in the queue, exactly like every other sealed input.

**Pre-registered budgets (50M rung; the measurement must come in ≤ each):**
- peak VRAM ≤ `DEVICE_BUDGET_BYTES` = 30 GiB (the node's existing device budget);
- peak host RSS ≤ `HOST_RSS_LIMIT_GIB` = 100 GiB (the node's existing RSS backstop);
- wall ≤ **1800 s** for one 50M `score_panel` pass (10k anchors) — a blowup-catching ceiling.
  Expected pass ≈ **420 s** (16.8 s at 2M × 25, linear in rows), so 1800 s is **~3–6× expected**,
  not a loose multiple: a real tile/byte-cap blowup or VRAM spill is 10–100× and sails past it,
  while the honest margin absorbs first-pass **cold IO** — the measurement pages the 76.8 GB fp32
  substrate from disk, ~40–80 s at 1–2 GB/s, which lands inside the budget (so the headroom is
  cold-start absorption, not slack). Ceiling, not a throughput target; the observed value is
  sealed for the record.

Budgets are declared HERE, before the measurement, so pass/fail is mechanical, not post-hoc.

## Bootstrap — cert-production mode (guard stays intact for all ordinary callers)

The measurement pass in (i) is itself a ≥8M `score_panel`, so it needs an explicit, tightly
scoped exemption to run without a pre-existing cert — and ONLY for producing one:

- A dedicated **cert-production entrypoint** (`experiments/produce_slim_scale_cert.py`) invokes
  `score_panel` with an explicit `scale_admission={"kind": "slim-cert-production", ...}` marker
  carrying the target release_sha + substrate identity + declared budgets. The guard permits
  ≥8M ONLY for this exact marker, and the pass's output is stamped `"purpose":
  "slim-scale-cert-production"` — it produces perf RECEIPTS, not a scientific gate panel.
- **Consumption side ENFORCED, not asserted.** The `"purpose": "slim-scale-cert-production"`
  stamp propagates into the measurement pass's output artifact, and the panel-CONSUMING side
  (the gate node + `resultcheck`) **REFUSES** any panel artifact carrying that stamp — raising
  rather than scoring it. So a confused future node that scored its real panel in production
  mode (budgets unchecked) cannot feed the output forward: the marker mode can produce receipts
  and nothing else. A seventh refusal plant (below) proves this fires.
- Every OTHER caller (the real panel node, `run_experiment`, any ad-hoc call) is unchanged: at
  ≥8M with no admission → **hard-raise** exactly as today; with a valid v1 or slim cert →
  proceed. There is no general "trusted caller" escape and no path a future round can ride
  through without either a cert or the explicit, self-documenting production marker.

## Guard edit — ADDITIVE second accepted form

`_require_score_panel_scale_admission` gains branches, with the v1 path byte-identical:
1. `scale_admission is None` or the R0169-view special-case → **existing code, unchanged**.
2. v1 production cert (`require_scale_performance_gate`) → **existing code, unchanged** (empty
   diff over `require_scale_performance_gate` / `validate_scale_performance_certificate` v3 /
   `_reopen_production_scale_evidence`).
3. **NEW**: slim cert form → `validate_slim_scale_admission(...)` (new function): checks (i)–(iv)
   above; returns a certificate record on success.
4. **NEW**: `{"kind": "slim-cert-production", ...}` marker → permit-and-stamp (measurement mode).

**Refusal plants (must fire in tests):** a slim cert with (a) mismatched `release_sha`,
(b) any missing receipt, (c) a measurement exceeding any declared budget, (d) a missing/altered
regression check, (e) a missing/altered release-preflight, (f) a broken input digest, and **(g) a panel artifact
carrying `purpose="slim-scale-cert-production"` fed to the gate node / `resultcheck`** — each
raises. Plus a positive control: a well-formed slim cert validates, a well-formed v1 cert still
validates, and absence still hard-raises.

## Node plumbing (additive; scoring math byte-identical)

`experiments/round0267_nodes.py::run_panel` builds `row_derivation` from the fp32 50M substrate
memmap it already opens (`source`), assembles the slim `scale_admission`, and passes it to the
single `score_panel(...)` call (line ~1027, serving both the salvaged seed-42 and the 43/44
paths). `experiments/prepare_round0267_queue.py` seals the slim cert path as a `score_panel`-node
input. The diff over scoring math (panel_v2 metric paths) is EMPTY.

## Tests, review, cost

- Contract tests: slim-form validates on a fixture; v1-form still validates; absence hard-raises;
  all seven refusal plants fire (incl. the consumption-side stamp refusal); the treatment/scoring
  digests are unchanged by this plumbing.
- Subagent-under-review + mechanical hunk audit (every hunk additive; v1 validator + scoring
  math untouched, shown as empty diffs over those functions).
- Cost: one 50M measurement pass + the regression fixture, **well under 1 GPU-h**; standing
  >2 GPU-h pause trigger applies. The real panel re-run (3 seeds) is separate, already scoped.

## Durability

This slim-runner ≥8M admission becomes the **standing** mechanism for slim-runner rounds:
recorded in result-0267 and the round-program docs. **100M inherits it** with only a new
measurement pass at its scale + release — no v1 reactivation, ever. Together with the
pre-flight-checklist item (enumerate scale-conditional guards before any first-at-scale round),
this closes the five-trip 2M-tested/50M-first pattern.

## Addendum rider (for the delegate to co-sign with this doc)

Appends to `plan-50m-stage-2026-08-15.md`: "≥8M operational admission is satisfied via the
slim-runner scale-performance path (round0005-equivalent evidence — a measured `score_panel`
pass at target scale on this round's own substrate under this release, + ≥4× regression +
release-preflight + digest-bound queue input), not the retired-v1 controller path. Performance
admission only; every scientific criterion stands as pre-registered."
