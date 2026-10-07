# Optional bounded affine retrieval

`basemap.affine_projector.BoundedAffineProjector` projects stored 1536D embeddings into 192D retrieval coordinates using the fixed affine192 seed2026100657 model. Its CPU implementation passed exact comparisons with the original affine inference code in two fresh processes. This is an optional package with explicit model and coordinate identities; no default changes.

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

The historical GPU affine experiment reached 98.546% source-macro B250 on its 2048-query/1M-reference panel, as recorded in the [mechanism comparison](RESIDUAL_PROJECTOR.md#historical-affine-correction-control). That historical GPU result and this CPU implementation qualification are different evidence. CPU retrieval quality, fresh affine transfer, ANN performance and serving latency remain unmeasured here. The qualification proves exact implementation behavior on its exposed support rows, not those broader claims.
