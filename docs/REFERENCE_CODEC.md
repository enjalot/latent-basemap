# Optional reference codec

`basemap.reference_codec` is an explicit experimental wrapper around the existing `CompositeLens`. It adds no default registration, query encoding, search engine or index. The existing composite package, bundle manifests and coordinate identities are unchanged.

```python
import torch
from threadpoolctl import threadpool_limits
from basemap.reference_codec import ReferenceCodecLens, decode_references
from basemap.composite_lens.composite import INPUT

# In a fresh CPU process, before any parallel Torch work or CUDA initialization:
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
with threadpool_limits(limits=1, user_api="blas"):
    lens = ReferenceCodecLens(bundle_root, manifest_sha256=trusted_manifest_sha256,
                              experimental=True)
    # raw is stored FP16 decoded to FP32, with the original input contract.
    # row_ids is ordered int64; duplicates remain duplicates.
    outputs = lens.project_and_assign(raw, input_contract=INPUT, row_ids=row_ids)
    packet = lens.encode_references(raw, input_contract=INPUT, row_ids=row_ids)
    decoded = decode_references(
        packet, expected_encoded_identity=packet.encoded_identity,
        expected_coordinate_identity=lens.coordinate_identities['retrieval192_unit'])
```

Set the Torch policy once at process startup; keep the BLAS context active for construction and every API call. Run this CPU wrapper without initializing CUDA. In an existing application, do not silently reset an incompatible thread or device policy: use a correctly configured process. `raw`, `row_ids`, `bundle_root` and `trusted_manifest_sha256` are caller-provided, explicitly bound inputs.

`project` and `project_and_assign` preserve FP32 display2, display3, learned cluster96 and PCA retrieval192 outputs. Assignment uses the existing learned96 partition. Encoding performs one complete original public projection and casts only its unit PCA192 references through NumPy FP16. Decoding returns FP32 without renormalization. The policy is CPU padded256, one BLAS/four Torch threads; other policies are rejected. Runtime files are resolved from the imported composite package and checked against the same code hashes, without installation-specific paths.

The generic codec can serialize explicitly identified reference batches of width96 or192, at most4096 rows. The wrapper projects only192; it does not derive PCA96 by slicing192. `save_references` creates a flat new directory containing `codec.json`, `codes.npy` and `row_ids.npy`. `load_references` requires caller-pinned manifest, coordinate and encoded identities. This identity declaration does not independently qualify an arbitrary external producer.

At192 dimensions the code payload is384 bytes per reference, compared with768 FP32 bytes. IDs, headers, manifests, model/PCA/partition files and any future index are additional. Decoding needs768 transient bytes per reference. Width96 generic batches use192 retained/384 decoded coordinate bytes. Encoding and validation cost time; smaller storage does not imply lower latency.

Canonical integration replay passed on the already exposed 256-row fixture, repeated to seven fixed request sizes in two fresh CPU processes. All 14 coordinate/assignment/codec certificates exactly matched both original qualified-process certificates; the original manifests and encoded identities were preserved. Historical CPU-query/CPU-reference retrieval quality is pending a separate matched rescore. GPU64-query/GPU256-reference results cannot be inherited from coefficient equality, a query-only comparison or a small reference sample. No fresh quality, semantic grouping, human utility or new default is claimed.

The isolated distribution `basemap-optional-reference-codec` includes only `basemap.composite_lens` and `basemap.reference_codec`; the `basemap` namespace remains a namespace. The JSON code pins are included as package data. It does not package the repository's experiments or other basemap modules. Existing bundle runtime version checks still apply after installation.

## Exact integration evidence

The root-controlled replay used request sizes 1/17/64/255/256/257/4096 under CPU padded256, BLAS1/Torch4 and interop1. These are repeated uses of the same 256 exposed inputs, not newly sampled rows. The qualification producer checked every original output, reference codec bit pattern and own-context split/reorder result. The independent JSON audit checked the retained certificates, canonical code/import identity, grant/clock/resource chain and completed child exits; it did not independently decode inputs or rerun the model.

- [Actual canonical replay result](evidence/reference-codec/integration-replay-result.json), SHA256 `11ca0578620a1d344dc5753eb030a02f1f193becd783410adb1e2b25f458e1af`.
- [Independent JSON certificate audit](evidence/reference-codec/integration-replay-audit.json), SHA256 `71b0a7bc1f26555b8dc2e07073e8ad1c1ff94147478d2f3147950b2f8debce4a`.

The two JSON files are exact copies of the completed receipts. Their embedded research paths identify original provenance, not portable loader dependencies. This qualification supports this bounded CPU API/codec context only. Historical CPU retrieval quality remains pending its separate matched screen; no GPU quality equivalence, search latency, index performance or default promotion is established.
