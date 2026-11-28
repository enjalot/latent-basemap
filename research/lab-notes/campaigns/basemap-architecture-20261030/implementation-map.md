# Future implementation boundaries

Read-only runtime audit, October 30, 2026. No runtime file was edited, no model was loaded and no experiment started. These notes identify the integration work required before the proposed GPU hours can yield interpretable results.

## Current extension points

The read runtime is `/home/enjalot/code/latent-basemap`. Its [model file](/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py) defines `MLP` and `ResidualBottleneckMLP`; the latter has a ReLU after its up-projection and a linear display readout. The [model factory](/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/core.py:300) accepts only `mlp` and `residual_bottleneck`. A new architecture is therefore not currently selectable by changing an output dimension alone.

The same file's save/load path records architecture name, a fixed set of dimensions/loss options, model state and pipeline provenance, then reconstructs the configured model before loading weights. New latent heads, memory tensors, routing state or chart frames require an explicit reconstruction schema. Saving an arbitrary state dictionary without that schema is insufficient.

The `_apply_warm_start` path deliberately follows graph/pipeline admission and fresh model initialization. A future extension must preserve that validation order. Installing a preloaded model early merely to bypass the current factory would defeat the documented guard and obscure initialization/warm-start provenance.

## A small common research interface

The research harness should separate three operations while sharing computation where the architecture allows it:

```text
encode(canonical_x) -> hidden bundle needed by this architecture
root(hidden_bundle) -> canonical 2D/3D root coordinate
chart(hidden_bundle, view_id, frozen_view_state) -> coordinate or ineligible
```

This is a sketch, not a requirement that every proposal use an identical bottleneck. Attention-before-compression may need chart queries to access an earlier representation; an independent-head model may need only one shared code. A wrapper can retain `forward(x) -> root_coordinate` for existing evaluation while exposing a separate training bundle. The implementation must not silently detach a hidden path, recompute it under a different precision, or charge an auxiliary head to serving when the released output does not need it.

Gradient-path comparisons need explicit module boundaries. For example, P4's continuing-latent control stops the display gradient at the code boundary while retaining the latent objective and updates. Freezing the entire encoder would implement the wrong control. Similarly, a finite unroll must differentiate through the released sequence, not substitute an equilibrium derivative.

## Reuse admission is an exact metadata join

The independent [information/reuse audit](reviews/portfolio-information-audit.md) supplies the producer/consumer map and INFO-1–INFO-6 findings. Apply its following minimum record before claiming a saved task or equal information; this is a prospective implementation contract, not a claim that any cache already exists.

| Required group | Bound identity |
| --- | --- |
| Producer and output | Checkpoint/build/constructor/step hash; module or tap; transform; semantic role; shape, layout and units. A generic name such as `h32` is insufficient. |
| Information | Source/PCA/normalization identities; ordered rows and family roles; graph/teacher/calibration ancestry; verified known union/subset relations; explicit unknown upstream overlap. Derived labels are a separate product even when their rows were already exposed. |
| Operation | Exactly one of immutable read, within-update common computation, weight clone with reset, complete-state branch, or exact continuation. Bind the frozen/trainable modules, gradient paths and state hash. |
| Numerical export | Stored/computation dtype, rounding and reduction order, canonical batch policy, generated bank bytes, folding/quantization version and qualification result. Mathematical equality alone is insufficient. |
| Cache/evaluation | Producer step; row IDs/order; output/frame/view; query/reference/source-truth/eligibility/tie identities; population revision; fitting versus diagnostic versus serving use. |
| Service | Complete source and parent dependencies; F/A interface; routing/default-view/fallback rules; reference materialization and index identities. |
| Cost ownership | Existing versus newly produced asset; one charged task and bucket; all consumers; inherited attributed work; actual incremental production, load, conversion, validation and failure costs; qualified versus forecast status. |

Share an exact parent projection when this join passes. P1/M2/M4's 2D parent, P4's native3D parent, M2's separately trained g16 and M1's E32-scale are potential reuse opportunities with their stated restrictions. They are not one common producer. P2's full token bank, P4's H-plus-x bypass and M3's private operator states must remain available to the controls that require them. Cross-space source widths do not imply compatible features.

Within an update, deduplicate evaluations of identical point/view keys only when the function permits it, then gather back every original event with its multiplicity and weight. A changing encoder's old feature cache cannot stand in for its current output. A weights-only clone cannot implement a full-state continuation. Generated matrices/prototypes are stored by bytes as well as seed; the same seed across libraries is not an artifact identity.

Graph reuse is limited to the compatible base graph or a specifically hashed transformation. Soft targets, weighted binary events, adaptive negatives and chart-incidence normalization are different objectives. Preserve each selected card's event law; no new harmonizing fit is required for a cross-track leaderboard. Model-independent source truth can be shared only with the same reference population and complete boundary mass. Coordinates, memberships, map ranks and selector labels remain separate products.

Before roster freeze, materialize these records only for proposed reuse edges. An unknown field blocks the corresponding reuse or equality claim; it does not reject the architecture. Charge the standalone dependency if it is necessary and cannot be reused within the allocation. Historical producer cost remains attributed, while only newly occupied work debits the future 48-hour ledger.

## Loss and event semantics are part of the experiment

The current kernel code distinguishes `legacy_lp`, `umap` and `gcauchy`. Its constructor default is not the same as every qualified parent recipe. The trainer also has clipping, soft negative caps, model-dependent false-negative weights and rank-window corrections. A formula written as radial BCE does not select these behaviors.

Each card therefore needs one explicit recipe that identifies:

- source graph/row manifests, target values and whether weights affect sampling, targets, external loss weights or a stated combination;
- positive and negative joint distributions, self handling, repeated events, overlap duplication and original-event normalization;
- actual distance/kernel/guard/clamp, negative cap and all adaptive weighting switches;
- successful-update event IDs, auxiliary/overlap schedules, optimizer and learning-rate horizon, precision and failure/retry behavior.

A shared event generator and scalar loss fixture should be reused where the recipes truly agree. Different prospective objectives can still be compared within their own matched arms. They must not be presented as equal-objective continuations of an inherited champion. Keep the inherited model as a utility reference, and distinguish that comparison from the new architecture intervention.

The expensive qualification belongs to future execution. During this research session, the track fixtures check algebra, finite examples and specification; none certifies the actual trainer or GPU backward path.

## Release and resume artifacts

An architecture release should bind at least:

```text
schema/version, architecture identifier and exact constructor configuration
source/build/library fingerprints and qualified arithmetic path
canonical input/PCA/encoder references and known exposure manifests
trainable/frozen module states and non-parameter buffers
router, membership, overlap and fallback policies
view IDs, frames, release scales and transition-availability state
inference API and output dimensions
training producer/dependency hashes and exact scientific recipe
```

An execution checkpoint additionally needs optimizer/scheduler state, the next committed scientific event, RNG/counter state and continuation horizon. Weights-only exports and resumable checkpoints have different storage costs. A shared warm producer is built once in the work ledger but appears in every descendant's information provenance.

For a new release, qualify all outputs actually used: root, hidden code if cached, memberships, local coordinates and transitions. Mathematical pointwise independence is distinct from numerical singleton/reorder/mixed-batch/reload behavior. If the only qualified path requires a fixed canonical batch shape or per-record execution, charge its actual latency; do not quote an incompatible faster path. A folded attention export or quantized cache is another versioned arithmetic path and needs its own parity/quality qualification.

## GPU time is not the only implementation cost

Track forecasts currently assume mathematical models, not measured kernels. The cost-only admission pilot must include endpoint gathers/reuse, accumulation, all backward paths, constrained-weight updates, caching, router/chart construction and mandatory scoring. An attention token tensor for all pair endpoints can dominate memory despite a small weight count; a small solver can be slow because it has sequential evaluations; a spectral target can be CPU/I/O limited.

Higher-dimensional state need not be retained for every served record. At 100M records, an FP32 32D cache alone is 12.8 GB, before IDs or indexes. Streaming a requested view or retaining only local display coordinates can avoid that particular cache, with different decoding/loading costs. Count the chosen system, not every possible cache and not weights alone.

The future program should use separate GPU-execution and CPU-scoring queues under the then-current coordination/resource rules. This research does not create leases or modify the active campaign. At admission, refresh code/artifact fingerprints, final baselines and available disk/host/GPU resources. Prefer compatible existing graph/truth assets and streamed scores; no graph or reserve expansion is implicit in an architecture card.

## Keep engineering and science states distinct

An equation-level proposal can be mathematically valid but unimplemented. A CPU primitive can pass while its tensor/autograd version is unqualified. A qualified model can be too slow to complete the full paired roster. A completed valid fit can fail its mechanism or show a useful tradeoff. Record these as different outcomes.

The first GPU reservation should follow a reviewable implementation and complete pilot forecast. Engineering preparation can continue on CPU before that reservation; a failed setup must not consume an open-ended fraction of the 48 GPU-stage hours. If the mandatory paired comparison cannot fit, reduce optional scope prospectively or mark the card resource-limited, retaining its literature and math for later work.
