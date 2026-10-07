# Optional bounded residual retrieval

`basemap.residual_projector` provides an experimental retrieval-only projector for two fixed numeric exports: residual96 seed2026100644 and residual192 seed2026100653. Its coordinate policy is CPU padded256. Actual CPU qualification passed against the original frozen arithmetic in two fresh processes. A separate historical quality comparison now matches the same-width GPU FP16-reference B250 contribution for every tested query; this package introduces no default. GPU evidence alone would not establish that CPU-context result.

```python
import torch
from threadpoolctl import threadpool_limits
from basemap.residual_projector import BoundedResidualProjector, INPUT, decode_references

# Once, in a fresh CPU process before parallel Torch work or CUDA initialization.
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision("highest")
with threadpool_limits(limits=1, user_api="blas"):
    projector = BoundedResidualProjector(
        bundle_root, manifest_sha256=trusted_manifest_sha256, experimental=True)
    queries = projector.project_queries(raw, input_contract=INPUT)
    packet = projector.encode_references(raw, input_contract=INPUT, row_ids=row_ids)
    decoded = decode_references(
        packet, expected_encoded_identity=packet.encoded_identity,
        expected_coordinate_identity=projector.coordinate_identity)
```

The caller supplies a trusted manifest hash, raw1536D stored FP16 embeddings decoded exactly to FP32, and ordered int64 row IDs. At most4096 rows are accepted per call. Duplicate IDs are preserved. Raw zero-norm or nonfinite rows are rejected. Empty input has an explicitly shaped empty output. Keep the thread context active for construction and every API call. Existing applications should use a correctly configured process; the library does not reset incompatible thread or device settings.

Queries remain FP32. Reference encoding casts the same CPU unit coordinates through NumPy FP16; decoding returns FP32 without renormalization. Width96 codes use192 bytes per reference and width192 codes384 bytes. Decoded coordinate buffers use384 and768 bytes per reference. Row IDs, model/PCA assets, packet headers, runtime libraries and any index are additional. Smaller codes do not imply faster projection or search.

The CPU projector preserves the frozen radial residual formula, source normalization and signed-zero-preserving inference addition. It uses Torch FP32 PCA and residual operations, then NumPy FP32 output normalization, with fixed zero padding to256. This is a new coordinate identity; it is not the archived GPU64-query/GPU256-reference identity. There is no fitting, GPU fallback, search or grouping API.

The versioned residual codec has its own context and encoded identity. Its code matrix uses the same FP16 cast/decode policy as the existing codec, but its metadata is intentionally distinct. Existing `basemap.reference_codec` packets continue through that unchanged module. Neither loader silently reinterprets the other's packet context.

This additive package preserves the existing CompositeLens, ReferenceCodecLens, learned96 partition, display2/display3 outputs, old manifests and all seven runtime files. Applications can keep their display and grouping flow separate from this optional retrieval projection. No scientific quality or promotion is implied by installing the package.

## Validation and available local bundles

The [actual qualification](evidence/residual-projector/CPU-qualification-result.json) covers both fixed models at request sizes0,1,17,64,255,256,257 and4096. Query and reference FP32 bytes, FP16 code bytes, decoded bytes, regrouping and reversed row order match the original CPU256 arithmetic. Both independent process certificates match. The [independent JSON review](evidence/residual-projector/actual-claims-review.json) closes the certificates and execution records. The [root observation](evidence/residual-projector/CPU-qualification-root-observation.json) records successful completion and process cleanup. The [canonical identity check](evidence/residual-projector/canonical-integration-identity.json) verifies that all twelve runtime files match the qualified checkout, including the seven pre-existing files.

The portable constructor and codec also passed60 synthetic public API checks and11 relocated-wheel checks. These check identity rejection, invalid inputs, thread policy, zero residuals and codec separation. They do not measure retrieval quality or latency.

On this research machine, the qualified bundles are `/data2/latent-basemap-research/embedding-lens-20261005/optional-bounded-residual-projector-qualification-v1/bundles/96` and the sibling `192` directory. Their numeric files are hardlinks to the fixed existing exports. Read the trusted manifest hashes from the [bundle receipt](evidence/residual-projector/qualified-bundles.json); installing this package does not fetch or create model assets.

## Historical CPU retrieval quality

A fixed 2,048-query/1M-reference screen evaluated both public CPU projectors. Residual96 seed 2026100644 reached **94.628% source-macro B250**; residual192 seed 2026100653 reached **98.496%**. Each matched the saved same-width GPU FP16-reference comparator for all 2,048 query contributions. Both prespecified CPU-minus-GPU contrasts, all 10,000 shared paired within-source draws, and their family-of-two intervals were zero. The fixed bootstrap seed was 2026102656 with tails 0.0125/0.9875.

This is metric parity on the historical uneven nine-source panel, including a singleton source. It does not establish coordinate or neighbor-ID equality, fresh CPU quality, training-seed generalization, ANN performance or request latency. Both complete CPU reference-code banks and query coordinates were produced before CUDA initialization; the separate exhaustive-distance evaluator then used the GPU. Query coordinates stayed FP32; references were encoded to FP16 and decoded to FP32 without renormalization.

The saved audit independently replayed retained boundary credit and all paired draws. Exhaustive projection/search and unretained original-source classifications remain producer-certified within the stated saved-evidence limits. The first audit timed out; a reviewed membership-check optimization completed under a separate 120-second allowance drawn from the original transition reserve, preserving the 3,600-second whole deadline and combined 2 MiB audit cap. The failure remains retained. None of these results promotes a default or changes the API.

See the exact [root acceptance](evidence/residual-projector/cpu-quality-root-acceptance.json), [saved audit](evidence/residual-projector/cpu-quality-audit.json), [protocol](evidence/residual-projector/cpu-quality-protocol.json), [results](evidence/residual-projector/cpu-quality-result.json), [preserved timeout](evidence/residual-projector/cpu-quality-failed-audit.json) and [engineering amendment](evidence/residual-projector/cpu-quality-audit-amendment.json).

## Historical affine correction control

A separate GPU experiment replaced the hidden-layer correction with one zero-initialized 1536→192 affine layer (295,104 parameters), retaining the fixed support, PCA, loss, candidate policy, 15,000 successful updates, radial bound and final normalization. On the same historical 2,048-query/1M-reference panel, affine192 FP16-reference B250 reached **98.546%**, versus **98.147%** for PCA192 and **98.496%** for the fixed MLP192. The two prespecified contrasts were affine-minus-PCA **+0.399 percentage points [0.259, 0.570]** and MLP-minus-affine **−0.050 points [−0.103, −0.009]**, using 10,000 shared within-source draws and a family of two. Intervals condition on the fixed models, support and reference population; the uneven source panel includes a singleton.

The radial bound and final normalization make the complete affine-branch model nonlinear. This GPU result supports testing the simpler branch on fresh data. The public constructor above still accepts only its two qualified MLP exports. A separate optional [affine projector](AFFINE_PROJECTOR.md) now has an actual CPU inference qualification and its own coordinate/codec identities. Its separate historical CPU quality screen matched the GPU B250 contribution for every query. The planned fresh affine comparison stopped at an engineering cost gate before query selection, so fresh affine quality remains unmeasured. Neither study establishes ANN performance or serving latency, and no default was promoted.

See the exact [root acceptance](evidence/residual-projector/affine192-root-acceptance.json), [saved audit](evidence/residual-projector/affine192-audit.json), [protocol](evidence/residual-projector/affine192-protocol.json) and [results](evidence/residual-projector/affine192-result.json).

A separate [complete CPU projection timing comparison](AFFINE_PROJECTOR.md#complete-cpu-projection-timing) reports this fixed MLP192 API against affine192 for request sizes 1, 64 and 256. The per-process measurements include normalization and output copying; source fetch and search are outside their scope.

The [matched clustering follow-up](RETRIEVAL_CLUSTERING.md) uses these qualified CPU192 coordinates, affine192 and their same 50K-fit PCA192 control. Both prespecified clustering contrasts are unresolved on the exposed development panel; the retrieval results do not establish a grouping advantage.
