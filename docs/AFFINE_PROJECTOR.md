# Optional bounded affine retrieval

`basemap.affine_projector.BoundedAffineProjector` projects stored 1536D embeddings into 192D retrieval coordinates using the fixed affine192 seed2026100657 model. Its CPU implementation passed exact comparisons with the original affine inference code in two fresh processes. A separate historical quality screen matched the saved GPU neighborhood score for all 2,048 tested queries. This is an optional package with explicit model and coordinate identities; no default changes.

The correction uses one affine layer, a relative radial bound of 0.05 and final unit normalization. The complete mapping is nonlinear. Its reference codec stores 192 FP16 coordinates, or 384 coordinate bytes per row.

```python
import torch
from threadpoolctl import threadpool_limits
from basemap.affine_projector import (
    BoundedAffineProjector, INPUT, decode_references,
)

# Set once in a fresh CPU process, before parallel work or CUDA initialization.
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision("highest")
with threadpool_limits(limits=1, user_api="blas"):
    projector = BoundedAffineProjector(
        bundle_root, manifest_sha256=trusted_manifest_sha256, experimental=True)
    queries = projector.project_queries(raw, input_contract=INPUT)
    references = projector.encode_references(
        raw, input_contract=INPUT, row_ids=ordered_int64_ids)
    decoded = decode_references(
        references,
        expected_encoded_identity=references.encoded_identity,
        expected_coordinate_identity=projector.coordinate_identity)
```

Supply finite stored FP16 embeddings decoded exactly to NumPy FP32, together with ordered int64 row IDs. Calls accept at most 4096 rows. Empty batches retain their expected shape, and duplicate IDs retain their order. Zero-norm raw rows and incompatible input, thread, device or model contexts are rejected. Keep the declared thread context active during construction and calls.

Queries remain FP32. Decoded reference coordinates are FP32 without renormalization. IDs, model/PCA assets, headers, runtime dependencies and indexes add storage beyond the coordinate bytes. The API provides projection and bounded reference batches; it performs no fitting, clustering or search.

The CPU context pads calls to 256 rows and has a distinct coordinate identity from the archived GPU contexts. Its affine reference codec also has a distinct identity from the existing MLP residual codecs. The twelve existing runtime files for display, grouping, PCA references and residual projection remain byte-identical.

## Qualified local bundle

On this research machine, the bundle is at `/data2/latent-basemap-research/embedding-lens-20261005/optional-affine192-projector-qualification-v1/bundles/192`. Copy its three files together when moving it. The trusted `manifest.json` SHA256 is `125abc5490e1a418f785c387d01f361b83f42fe81fc39b60e1a0b9b431f83bf6`. Installing the Python package does not fetch model assets. The [bundle receipt](evidence/affine-projector/qualified-bundles.json) binds both numeric assets and their provenance.

## Validation and scope

The [actual qualification](evidence/affine-projector/CPU-qualification-result.json) used 256 already-exposed support rows, expanded or reordered to request sizes 0, 1, 17, 64, 255, 256, 257 and 4096. Both fresh processes matched the original CPU256 implementation exactly for query/reference FP32 bytes, FP16 codes, decoded coordinates and row IDs. Regrouping and reversal passed. Each process also saved and restored a real 257-row reference packet. The [root acceptance](evidence/affine-projector/CPU-qualification-root-acceptance.json) and [execution observation](evidence/affine-projector/CPU-qualification-observation.json) retain the actual process and resource records. An [independent saved-JSON review](evidence/affine-projector/actual-claims-review.json) verifies both process certificates and their scope.

Separate synthetic checks cover zero, unclipped and clipped corrections; old-codec separation; malformed inputs; and opt-in, identity and thread-policy rejection. Synthetic profiles were substituted only inside those tests.

## Historical CPU retrieval quality

The public CPU projector reached **98.546% source-macro B250** on the fixed 2,048-query/1M-reference panel. B250 measures the fraction of source-space top-15 neighbor credit captured in the projected top 250, with boundary ties handled explicitly and source groups weighted equally. Every query contribution matched the saved affine GPU comparator. The prespecified CPU-minus-GPU contrast, its 10,000 paired within-source bootstrap draws and its interval were all zero (one contrast, seed 2026102661, tails 0.025/0.975).

This is metric parity on an already-exposed panel with nine uneven source groups, including a singleton. It does not establish coordinate or neighbor-ID equality, fresh CPU quality, training-seed generalization, ANN quality or request latency. The complete CPU reference bank and query coordinates were produced before CUDA initialization; a separate GPU evaluator performed exhaustive distance scoring. Queries remained FP32, and FP16 references were decoded to FP32 without renormalization.

The independent saved audit replayed retained ordered neighbors, boundary credit and all bootstrap draws. Complete projection/search and original source truth remain bound producer certificates. All 2,048 scored rows had strict mapped cutoff gaps and fast source certificates, allowing exact replay of their retained boundary credit. Qualification, projection/scoring, analysis and audit durations describe experiment stages, not serving latency.

See the [root acceptance](evidence/affine-projector/cpu-quality-root-acceptance.json), [saved audit](evidence/affine-projector/cpu-quality-audit.json), [protocol](evidence/affine-projector/cpu-quality-protocol.json) and [results](evidence/affine-projector/cpu-quality-result.json). The separate GPU [mechanism comparison](RESIDUAL_PROJECTOR.md#historical-affine-correction-control) compares affine, PCA and MLP quality on this historical panel.

## Complete CPU projection timing

Two fresh CPU processes compared the qualified affine192 and MLP192 public `project_queries` calls on fixed prefixes of 256 stored embeddings. Each context had two warmups and 20 measured calls, with alternating endpoint order. Both APIs return 192 FP32 coordinates and internally pad to 256 rows. Timers include public validation, normalization, projection and a contiguous output copy.

| Process | Request rows | Affine median / p95 (ms) | MLP median / p95 (ms) |
| --- | ---: | ---: | ---: |
| 0 | 1 | 1.020 / 1.265 | 1.261 / 2.837 |
| 1 | 1 | 1.021 / 1.141 | 1.260 / 1.519 |
| 0 | 64 | 1.295 / 1.455 | 1.537 / 5.108 |
| 1 | 64 | 1.294 / 2.055 | 1.539 / 4.202 |
| 0 | 256 | 2.140 / 3.148 | 2.396 / 5.060 |
| 1 | 256 | 2.153 / 4.110 | 2.389 / 4.935 |

These are descriptive observations on this machine, with four Torch threads and one BLAS thread. Repeated calls are not independent performance samples; OS and library caches were uncontrolled. Module/runtime setup, input-file reading and model construction are reported separately. The measurements exclude embedding generation, per-request source fetch, indexing/search, network and browser work. They do not establish latency dominance or end-to-end serving performance. PCA was excluded because its current public wrapper also computes display and grouping outputs.

The saved audit checked all 264 warmup/measured records, endpoint order, repeated output digests and per-process statistics, including linear p95 quantiles and aggregate throughput. See the [acceptance](evidence/affine-projector/cpu-timing-root-acceptance.json), [audit](evidence/affine-projector/cpu-timing-audit.json), [fixed protocol](evidence/affine-projector/cpu-timing-protocol.json) and raw records for [process 0](evidence/affine-projector/cpu-timing-repeat-0.json) and [process 1](evidence/affine-projector/cpu-timing-repeat-1.json).

## Clustering uses a separate criterion

A separate [matched clustering study](RETRIEVAL_CLUSTERING.md) tested this CPU affine192 representation against its same 50K-fit PCA192 and MLP192 controls. Both clustering contrasts remain unresolved on the exposed development panel. Historical retrieval gains do not establish a clustering gain.

## Fresh transfer remains unresolved

A planned 512-query full-corpus affine comparison stopped during engineering, before new queries were selected. Its first attempt exceeded a generated-kernel-cache allowance. A bounded recovery under the same clock then failed the mapped-stage cost gate: a necessary forecast lower bound of 12,487.586 seconds exceeded the fixed 10,800-second limit. This was a cost admission failure, not a measured quality loss or full-stage runtime. No fresh affine result is accepted. Both attempts and their limitations are retained in the [failure acceptance](evidence/affine-projector/fresh512-failure-root-acceptance.json) and [independent cost review](evidence/affine-projector/fresh512-cost-review.json).
