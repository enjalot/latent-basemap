# Optional bounded residual retrieval

`basemap.residual_projector` provides an experimental retrieval-only projector for two fixed numeric exports: residual96 seed2026100644 and residual192 seed2026100653. Its coordinate policy is CPU padded256. Existing GPU results do not establish quality in this CPU context. Actual CPU qualification passed against the original frozen arithmetic in two fresh processes. A complete query/reference quality comparison in this CPU context remains pending; this package introduces no default.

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
