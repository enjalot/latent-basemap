# 2026-08-14 — R0265 seed-42 cross-check caught a sampling-mode treatment mismatch

**Machine:** GSV
**Assets:** run `gsv:/data/latent-basemap/runs/round-0265/queue-correction-1/`
(terminal: failed, 1/15 nodes, 0.84 GPU-h); seed42 coords
`.../artifacts/minilm-mixed-2m-fneg-x4-md000-seed42-r0265-v1/coordinates.npy`;
round `latent-labs/basemap-100m/round-0265-2026-08-14.md`; treatment closure
`gsv:~/code/latent-basemap-worktrees/round-0208/basemap/round0265_fneg_treatment.py`.

## What broke

R0265 (P4 gate family for the promoted fneg recipe) launched its 13 trains. The
pre-registered **seed-42 cross-check** — R0265's seed-42 cell must land
metric-close to the sandbox `umap-md000-x4-fneg10@2m` (collapse 1.062, fog 0.371)
— fired after seed42 finished (~49 min):

- collapse **1.034** (sandbox 1.062, Δ−0.028) — CLOSE ✓
- fog **0.093** (sandbox 0.371, Δ−0.278) — 4× cleaner, far beyond the 0.05
  tripwire and far beyond seed noise (sandbox fog seed spread ~0.01–0.05) ✗

## Root cause (confirmed both sides from the pipeline stamps)

The round trained a **different treatment than the one P1's GO was accepted on** —
they differ in the edge sampler:

| | promoted recipe (sandbox, what GO measured) | R0265 as-launched |
| --- | --- | --- |
| sampler | `DeviceEdgeSampler`, `weighted_effective=False`, `uniform_with_replacement=True`, pipeline `device_uniform` | `MiniLMMixedWeightedSampler`, `weighted_effective=True`, fuzzy-weight-proportional |

Weighted/fuzzy sampling emphasizes high-membership edges → tighter, cleaner
clusters → 4× lower fog, while collapse (spread) is nearly unchanged.

Two mechanisms, both fixed:
1. **Config:** `fneg_train_config` deep-copies R0217's template, which carries
   `optimizer.weighted_edge_sampling=True`, and never overrode it → the promoted
   recipe config itself said weighted=True.
2. **Train path:** the node wrapped the substrate in
   `MiniLMMixedTrainingInput` (R0217's pipeline), whose `prepare_round0034_training`
   **unconditionally** builds the weighted sampler and *raises* on uniform
   (`round0217_minilm_2m_pipeline.py:315`). The sandbox instead passed the **raw
   array** to `model.fit(X, precomputed_edges_path=…)`, which routes through
   core.fit's `device_uniform` DeviceEdgeSampler path (`core.py:658-686`).

## The fix (rework under review, not yet landed)

Route R0265's train through the raw-array uniform DeviceEdgeSampler path (mirror
the sandbox); pin `optimizer.weighted_edge_sampling=False` in the recipe with a
**5th refusal plant** (a weighted config must be REFUSED); read the runtime stamp
from `model._pipeline_runtime_info` and **fail closed** unless
`weighted_effective is False and uniform_with_replacement is True`; add sampling
mode to the sandbox `receipt_diff` checked fields so the class can't recur
silently.

## Consequences to disclose (delegate ruling, none fatal)

The **sandbox arms were never sampling-identical to R0217's *registered*
treatment** (R0217's sealed receipt = fuzzy-weight-proportional; the sandbox
device path ran uniform throughout). Therefore:
- **a.** The sandbox's internal contrasts (kernel, dose, fneg) stay valid — every
  arm shared the uniform sampler, so those comparisons isolated what they claimed.
- **b.** The "replay-baseline" was a replay of R0217's *constructor recipe under
  uniform sampling*, not a byte-true treatment replay — relabel it in the ledger;
  its close match to R0217's metrics is now evidence that sampling mode has modest
  metric effect at the 2M legacy config.
- **c.** The promoted treatment differs from the legacy registered treatment in
  **FOUR** fields, not three: kernel + dose + fneg + **sampling**. The R0265 result
  and every legacy-vs-fneg paired contrast carry that caveat. The promotion plan's
  treatment definition now names the sampling field explicitly (its absence from
  the treatment line is exactly how this slipped past every receipt check).

## Lesson

The pre-registered seed-42 cross-check earned its keep: it refused a
wrong-treatment gate family at **seed 1** (0.84 GPU-h), before the other 12 seeds
spent ~10 GPU-h. Cooperative abort worked cleanly — flag observed mid-batch,
in-band unwind, **no signal, no CUDA kill**. A metric tripwire on the first cell of
any multi-cell round is cheap insurance against treatment-definition drift.

## The fix, landed (correction-2 → correction-3)

Switching the train from R0217's weighted **wrapper** to the raw-array **device**
path surfaced two more R0217-inherited fields the wrapper path had made inert but
the raw-array path consumes — both caught at setup (0 GPU wall):

1. **Sampling + routing** (commit `f32ca61`): pin `weighted_edge_sampling=False`;
   pin the execution routing that makes `core.fit` select the uniform device path
   (`required_pipeline="device"` — a deliberate strengthening over the sandbox's
   `None`; `gpu_resident_data="auto"`; VRAM budget `10.0`); rewrite the inherited
   weighted `expected_pipeline_stamp` to the honest device-uniform stamp (kept the
   two rng-seed keys, so `SEED_BEARING_PATHS` is unchanged); two new refusal plants
   (`weighted_sampling_on`, `routes_off_device`).
2. **Manifest posture** (commit `7e3f575`): `_new_model` hardcodes
   `require_graph_manifest=True` + binds `graph_manifest_path` to the R0216
   `substrate-graph.json`; the raw-array path feeds that to `core.fit`'s P0-E
   validator, which wants core's `graph_manifest.v1` schema →
   `KeyError('n_nodes')`. Reset to the sandbox default (`require_graph_manifest=
   False`, `graph_manifest_path=None`) in `_build_fneg_model`; a pre-train identity
   check, so the map is unchanged — graph/substrate identity here is the round's
   sealed-input pack.

**Method that stopped the whack-a-mole:** diff the sandbox `BASE_KWARGS` (the
known-good promoted constructor) against every `_new_model` kwarg. After the two
fixes, all routing/manifest/budget kwargs match the sandbox (`require_full_budget=
True` is the lone residual — harmless-stricter, a post-hoc assertion, not a
training knob). A **setup smoke on the real sealed 2M inputs** then ran the full
fit setup and reached `pipeline=device / positive_sampling=uniform /
weighted_effective=False` — the sandbox reference exactly — BEFORE spending a
release cycle.

**Reusable lesson:** moving a round-program train from a pipeline **wrapper** to a
**raw-array** fit re-activates every constructor field the wrapper path bypassed
(sampler mode, pipeline routing, VRAM residency, manifest validation). Reconcile
them in one pass by diffing against the known-good sandbox constructor, and
validate with a real-input setup smoke, not by launching and watching seeds fail.

- **Next:** correction-3 (release `7e3f575`) training the uniform device path
  (stamp verified live). seed-42 in-flight tripwire re-armed (auto-aborts seeds
  43-54 on a clear disagreement with `1.0621`/`0.3706`); on terminal → result-0265
  with fitted family floors + R0264 provisional→family deltas + seed-42 comparison.
