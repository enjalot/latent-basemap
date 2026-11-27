# Candidate lens bundles for stored embeddings

`basemap.lens_bundle` loads an explicitly selected candidate bundle, projects stored embeddings, and assigns frozen geometric cluster labels. It does not choose a winning model, promote a default map, fit clusters, encode images, or provide ANN retrieval.

The current v4 research candidate contains independent native 2D and 3D maps plus a normalized joint-source 96D head. It remains `candidate_unpromoted`; numerical compatibility is not fresh quality confirmation or a promoted model choice. Its serving files are a closed `manifest.json` and numeric NPZ assets. Model checkpoints, training state and pickle converters are not part of this runtime. Obtain the manifest SHA-256 through a trusted release channel; hashing an unknown manifest yourself only identifies it, not its provenance. The loader checks the complete asset inventory, hashes, shapes, model/cluster bindings, runtime versions and inference policy.

## Input and numerical contract

Inputs are NumPy `float32` matrices, up to 4,096 rows per request. For the research candidate each row has 1,536 columns and must exactly represent the existing MONET FP16 stored embedding decoded to FP32, without renormalization. The caller must supply the manifest's `input.contract_id`. Dimension alone does not identify the embedding space. The producer's exact image preprocessing and encoder revision remain unpinned, so this API does not accept raw images or arbitrary 1,536-dimensional embeddings.

Projection uses Torch **CPU FP32** `F.linear`, ReLU and residual addition, with autocast disabled. Version 4 always uses a 256-row internal batch, zero-pads partial batches and discards padding before postprojection normalization. There is no NumPy or GPU projection fallback. The qualified runtime pins NumPy 2.4.4, SciPy 1.17.1 and Torch 2.11.0+cu128. Despite the Torch build suffix, inference here uses CPU tensors exclusively. A different numerical runtime needs separate qualification rather than editing the pins to bypass validation.

Configure four Torch intra-op threads and one inter-op thread before opening a bundle. These settings are process-wide: use a dedicated worker, and set OpenMP/BLAS limits to four before starting Python. Importing this module does not load Torch, change its thread settings or open a bundle. The CLI configures Torch when invoked; the Python API validates the caller's configuration. Version 4 copies real rows into a writable zero-padded buffer. Earlier versions copy read-only contiguous chunks into writable C buffers and reuse writable contiguous chunks; their numeric input values remain bit-identical. Read-only arrays and memory-mapped input files remain unchanged, and this adaptation avoids Torch’s read-only-array warning.

```python
import numpy as np
import torch
from basemap.lens_bundle import Bundle

torch.set_num_threads(4)
torch.set_num_interop_threads(1)  # Once, before starting inter-op work.

bundle = Bundle("/path/to/bundle", "<trusted-manifest-sha256>",
                allow_candidate=True)
contract = bundle.manifest["input"]["contract_id"]
rows = np.load("stored-rows.npy", allow_pickle=False)
coordinates, assignments = bundle.project_and_assign(
    rows, input_contract=contract, cluster="native3",
)
```

`project_and_assign` returns all declared projections and the selected frozen
assignments from one `project()` invocation. It accepts raw rows, the input
contract and a cluster name; there is no public parameter for supplying external
coordinates. Existing `project()` and `assign()` methods remain available.
Calling those two methods separately still projects twice. One invocation can
evaluate multiple models and padded batches; it does not mean one matrix
multiplication. No latency benefit is claimed without a paired measurement.

Projection keys and cluster names come from the manifest. The current v4 candidate exposes `native2`, `native3` and `joint96-unit`. The older v2 candidate used `joint-source48`; names and identities must be read from the selected manifest. The 2D and 3D outputs are independently trained maps, not camera projections of one coordinate system. The 96D output is a retrieval representation, not a directly readable spatial display.

## Explicit retrieval geometry in version 3

The candidate `lens-bundle-v3` schema adds 96D and 192D retrieval heads and requires a `postprojection` object on every projection. Display heads use `{"mode": "none"}`. Retrieval heads can use that raw policy or this exact normalization policy:

```json
{
  "mode": "unit",
  "implementation": "NumPy_FP32_norm_axis1_keepdims_then_FP32_divide",
  "epsilon": 1e-30,
  "zero_policy": "divide_by_max_norm_epsilon_zero_stays_zero"
}
```

Normalization happens after CPU FP32 projection. It divides each coordinate row by `max(np.linalg.norm(row), np.float32(1e-30))`; zero rows stay zero, and nonfinite norms fail validation. Tiny nonzero rows can underflow in the FP32 norm calculation, so the declared arithmetic does not guarantee unit length for every possible input. Input embeddings retain the same raw stored-FP16 contract. Cluster coordinate identities bind the schema, projection width and complete postprojection policy, so changing geometry requires a corresponding cluster artifact and qualification. Named numeric weight keys are `retrieval48`, `retrieval96` or `retrieval192`; an exporter using `output.weight` must explicitly rename and qualify those tensors.

Version 2 preserves its existing raw projections and coordinate identities, and rejects a postprojection field. Version 3 support alone does not qualify or promote a wider model: actual exported-model and cluster replay must pass before a new bundle is released. The earlier v2 qualification below applies to its original manifest.

## Frozen assignments

`assign` projects inputs internally, so callers cannot accidentally attach arbitrary coordinates to another model's cluster artifact. Five fitted reference neighbors vote for a leaf and its parent. Distances use SciPy FP64 squared Euclidean arithmetic in batches of 128; exact distance ties follow original fit position, and vote ties follow the first neighbor.

The policy first tests the leaf, then the parent, otherwise leaving the point unassigned. Confidence above its threshold passes regardless of radius; **radius only breaks confidence ties**. Thus a distant, high-confidence point can be assigned. This is distinct from the separate source-support radius diagnostic in the research study and provides no semantic, novelty or universal coverage guarantee. Thresholds and fitted reference coordinates are never recalibrated by this runtime.

Assignment output fields are `leaf_vote`, `parent_vote`, `leaf_confidence`, `parent_confidence`, `radius_squared`, `level`, `leaf` and `parent`. Levels are 2 for a leaf, 1 for parent fallback and 0 for unassigned. Missing leaf or parent labels are −1. Input order is preserved. Outputs remain conditional on the declared numerical and batching policy.

## CLI

Run from the repository root in an environment with the pinned dependencies. Installing the nested `basemap/pumap` package alone does not install this repository module. Set `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4` and `MKL_NUM_THREADS=4` before launching. Each command needs explicit candidate opt-in:

```bash
python -m basemap.lens_bundle verify \
  --bundle /path/to/bundle --manifest-sha256 '<trusted-sha256>' --allow-candidate

python -m basemap.lens_bundle project \
  --bundle /path/to/bundle --manifest-sha256 '<trusted-sha256>' --allow-candidate \
  --input stored-rows.npy --input-contract '<manifest-contract-id>' \
  --output projected.npz

python -m basemap.lens_bundle assign \
  --bundle /path/to/bundle --manifest-sha256 '<trusted-sha256>' --allow-candidate \
  --input stored-rows.npy --input-contract '<manifest-contract-id>' \
  --cluster native3 --output assigned.npz
```

The input is a numeric NPY. Outputs are numeric NPZs accompanied by a JSON stdout receipt containing candidate status, manifest digest, input contract and row count. Existing output paths are never replaced, and outputs cannot be placed inside the closed bundle directory. A complete archive is published atomically on the local filesystem. Validation failures return a nonzero exit code.

## Qualification and remaining limits

The Torch v2 research runtime passed the original 256-row exposed replay across full, reverse, 128-row, 17-row and selected singleton requests. Its independent reference used the original training model and cluster assignment implementation. Coordinate tolerances were absolute 1e-4 + relative 1e-5; radius-squared tolerances were absolute 1e-8 + relative 5e-5; all assignment IDs, votes, confidences and decisions matched exactly. The earlier NumPy v1 failed the radius bound and remains a separate failed contract; v2 did not widen tolerances, replace replay rows, alter weights or refit thresholds.

Qualification result SHA-256: `068d61607cef65dcc43784f381d8b6087e7aefbc06674edc0eea6a0b66993f4d`.
Qualified bundle manifest SHA-256: `8f3aa2b4520a9f5e5766d33b6c2500e97cc0cd2b3853d2d8967827ec48cd2ccf`.

This is numerical compatibility on a fixed development panel, not fresh quality confirmation or model promotion. The repository package preserves the qualified assignment AST and numerical projection operations, with one explicit input-buffer adaptation for read-only chunks; focused synthetic tests cover runtime contracts, geometric assignment edge cases, integrity failures and CLI behavior. Research weights, coordinates and query identities are not included in this change.

The packaged repository runtime also passed a real 256-row replay against the qualified v2 bundle: read-only arrays and read-only memory maps across all five request variants. Coordinates and assignment fields matched exactly within each variant; the original cross-variant tolerances and exact decisions also passed, with no warnings or input changes. The final receipt SHA-256 is `bf67c9b517f5c49543f1d6cfca30115ec268b8cb9f3d179a2a9223f262130bcf`. An earlier harness attempt completed the comparisons but failed while writing timing metadata because it held a stale imported state variable; the corrected harness preserved all numerical operations and checks.

The candidate `lens-bundle-v4` schema fixes projection arithmetic at 256 rows per
model call. Partial requests are copied into a zero-filled FP32 batch and the
padding is removed before any output normalization. Its inference engine is
`torch-cpu-fp32-residual-fixed256-v4`, with
`projection_padding: zero-fill-FP32-leading-real-rows-truncate-before-postprojection`
and `projection_padding_value: 0.0`. This policy is part of coordinate identity;
old cluster bindings cannot be reused without an explicit qualification.

This addresses a measured v3 singleton discrepancy: coordinates stayed within
tolerance and assignments were identical, but a native 3D cluster radius exceeded
the frozen replay tolerance. The actual v4 replay retained those tolerances and passed all 12 contexts: read-only
arrays and memory maps, each in full, reversed, 128-row, 64-row, 17-row and first-16
singleton requests. Maximum coordinate and radius-squared differences were zero;
all assignment fields matched exactly. This is a new qualified coordinate identity.
The failed v3 radius replay remains a separate retained failure. V2 and V3
continue to use their existing unpadded final batch. A schema implementation is
not a model promotion; actual candidate replay and fresh evaluation are separate.


Current v4 manifest SHA-256:
`638ea4c2203882858922bde0684c7815af1bf237b17f791ba698d069368469c8`.
Actual replay result SHA-256:
`6b23272fb90c9ca93371a9f0221d08290d8d34a061d5161b3c0bab08100a2d3d`.
Original v4 `basemap/lens_bundle.py` SHA-256:
`7465b0eb2478865aed1c4ca6dca2e6445155617648c7c262c98dcb85ae1865cc`.
These identify this candidate and its original numerical evidence, not permission
to substitute another bundle or infer fresh-confirmation status.

The additive combined API was then qualified on both existing v4 bundles across
all four available clusters and twelve read-only/memory-mapped request contexts
per cluster (48 checks). All coordinate and assignment dtypes, shapes and bytes
matched the old `project()` followed by `assign()` calls, with one projection
invocation per combined call. Input bytes and bundle contracts were unchanged.
This checks numerical compatibility on the existing exposed 256-row fixture; it
does not establish a latency improvement, quality equivalence between models or
new model promotion. Historical double-projection timings remain separate.

Combined API runtime SHA-256: `df35d293485d8fdb48b0a138d817632340aa854e9fa90186e25b97d9f742f383`.
Actual combined API qualification SHA-256: `190bf5a67cca779e5ef450277f13bb4b59c79877bf9449bdf55f78456fc6bc3e`.
Its terminal receipt SHA-256: `96107c22446f01ddb8706f3e10a340e60416a6c1ec9bba513a3de1fc803e6fb1`.

## Row IDs and portable receipts

The additive `basemap.stored_lens` adapter calls the public `Bundle` methods and
preserves their qualified numerical behavior. Use it when coordinates need to stay
associated with application row IDs:

```bash
python -m basemap.stored_lens verify \
  --bundle /path/to/bundle --manifest-sha256 '<trusted-sha256>' --allow-candidate

python -m basemap.stored_lens transform \
  --bundle /path/to/bundle --manifest-sha256 '<trusted-sha256>' --allow-candidate \
  --input stored-rows.npy --row-ids row-ids.npy \
  --input-contract '<manifest-contract-id>' --cluster native3 \
  --output rows-with-coordinates.npz
```

`row-ids.npy` is a one-dimensional integer or fixed-width string array matching
input order. Repeated IDs are preserved; the adapter performs no lookup, sorting
or deduplication. The 4,096-row input limit still applies. Omit `--cluster` to
request coordinates alone. With a cluster, the adapter uses `project_and_assign`
and records `projection_calls: 1`. All row IDs, projection/cluster identities and
assignment fields are preserved. This call-count reduction is not a measured
latency claim.

The NPZ contains `row_ids`, `projection__<name>` arrays, optional
`assignment__<field>` arrays, and `receipt_json` as UTF-8 bytes in a `uint8` array.
It can be loaded with `allow_pickle=False`. The embedded receipt records candidate
status, the trusted manifest digest, input contract, projection dimensions,
postprojection policies, checkpoint/coordinate identities, selected cluster and
frozen cluster policy/artifact identity. The JSON stdout receipt additionally
hashes the complete output archive. Save that receipt if external file integrity
verification is needed. Outputs are created atomically outside the closed bundle
and existing paths are never overwritten.

```python
from basemap.stored_lens import transform_rows

arrays, receipt = transform_rows(
    bundle, rows, row_ids, input_contract=contract,
    manifest_sha256="<trusted-manifest-sha256>", cluster="native3",
)
xy = arrays["projection__native2"]
xyz = arrays["projection__native3"]
# arrays["row_ids"] stays aligned with both maps and every assignment field.
```

Treat loaded bundle objects and their assets as read-only. Local leaf and parent
IDs identify this frozen geometric partition; they are not semantic category
names. Preserve unassigned rows and the coordinate identity when joining results.
The adapter neither installs an ANN index nor connects these coordinates to the
existing MiniLM browser viewer.

## Optional shared model candidate

The October 6 shared model export uses the existing v4 runtime. One joint96
trunk produces `joint96-display2`, `joint96-display3`, and `joint96-unit`.
The display heads are separate learned outputs; they are not prefixes of the
normalized retrieval vector. Only `joint96-unit` has a cluster binding.

On GSV, the bundle is at
`/data2/latent-basemap-research/embedding-lens-20261005/shared-multiview-candidate-v1/bundle`.
Its trusted manifest SHA-256 is
`6e9cbcb90db0e4fe6b6563115caac4c6016fa3ce85b93e6a2eab0eb5901eed34`.
Use the adapter commands above with that bundle and digest, and
`--cluster joint96-unit`. The input contract is unchanged. Output keys include
`projection__joint96-display2`, `projection__joint96-display3`, and
`projection__joint96-unit`.

The bundle occupies 61,457,234 bytes, compared with 175,224,930 bytes for the
existing native2/native3/joint96 candidate. These bundles offer different
display heads and cluster bindings: the shared export does not replace native
maps or carry their clusters. Its retrieval outputs, frozen partition and
thresholds are unchanged, with a new explicitly qualified coordinate identity.
The runtime evaluates the shared trunk once per padded batch within `project`;
`assign` still calls `project` internally; use `project_and_assign` when both
coordinates and assignments are needed from one invocation.

All twelve exposed replay contexts passed exact coordinate, radius and
assignment checks. Independent verification also passed. The producer result
SHA-256 is `e7f890d96d24f60c125978fd31b491cc32766990ba4b050683e72b39705d57db`;
the independent review SHA-256 is
`89831b27b54145d02d2f914b5852e03de05fcaf91cdc76a77fce9c9e4627e5d1`.
This qualifies numerical packaging, not fresh quality or model promotion.
Candidate opt-in is still required; confirmation endpoints remain fixed.

## Optional split composition

The separate [composite lens API](COMPOSITE_LENS.md) explicitly combines a small
network's displays and own normalized96D grouping with PCA192 retrieval.
It has its own closed schema, runtime policies and qualification. It is not a
replacement `Bundle`, a `stored_lens` default, or an ANN implementation.
