# Optional split composite for stored embeddings

`basemap.composite_lens.CompositeLens` is an explicitly selected experimental composition. One fixed small network supplies 2D and3D displays and a normalized96D grouping coordinate. A separate fixed50K-fit PCA supplies normalized192D retrieval coordinates. Assignments use the small network's own frozen96D partition, references and thresholds. PCA192 is not treated as an MLP or used for this composition's assignments.

This class does not register a default, change `Bundle` or `stored_lens`, encode raw images, train a model, refit a partition, or provide an ANN index. Its development evidence does not establish fresh PCA192 confirmation or equal quality between alternative grouping features. Obtain the manifest hash from a trusted release; the loader checks its closed schema, numeric assets, policies and identities.

```python
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from basemap.composite_lens import CompositeLens

torch.set_num_threads(4)
torch.set_num_interop_threads(1)  # Configure once in a dedicated CPU process.

# The selected manifest explicitly declares BLAS1/Torch4 or BLAS4/Torch4.
with threadpool_limits(limits=1, user_api="blas"):
    lens = CompositeLens("/path/to/qualified-bundle1",
                         manifest_sha256="<trusted-manifest-sha256>")
    result = lens.project_and_assign(
        stored_rows, input_contract=lens.manifest["input_contract"],
        row_ids=np.asarray(application_ids, dtype=np.int64),
    )
```

`stored_rows` must be a finite FP32 matrix containing the unchanged FP16-decoded stored embeddings,1536 columns and at most4096 rows. Zero source rows are rejected. The caller supplies the bound input contract and matching runtime policy; the class never changes threads or silently falls back. It requires the qualified NumPy2.4.4, SciPy1.17.1 and Torch2.11.0+cu128 CPU context, four Torch threads and one inter-op thread. Importing this package imports these libraries but does not open a bundle, initialize CUDA, change thread counts or read research assets.

`project()` returns `display2`, `display3`, `cluster96_unit` and `retrieval192_unit`. The network evaluates its shared trunk once per padded256-row chunk, using raw inputs and zero padding. PCA separately normalizes inputs, centers and multiplies by the full192-column basis; partial PCA batches repeat the first row to256. Both rich outputs receive their declared FP32 unit normalization once; zero projected rows stay zero. Displays retain raw coordinates. These distinct preprocessing and padding rules are part of each output identity.

`project_and_assign()` calls `project()` once and returns `row_ids`, `coordinates`, `assignments`, `coordinate_identities` and `cluster_identity`. Duplicate and reordered int64 IDs are preserved exactly; no lookup or deduplication occurs. Assignments consume only internally computed `cluster96_unit` coordinates, in128-row batches, with frozen five-neighbor voting and original fit-position tie order. There is no public API accepting externally supplied coordinates for assignment. One projection call still executes two branches and may contain several padded batches.

Assignment keys retain the research numeric schema: `raw__leaf`, `raw__parent`, `raw__leaf_confidence`, `raw__parent_confidence`, `raw__radius`, and `policy__` fields. Policy levels distinguish leaf, parent fallback and rejection; these geometric labels carry no automatic semantic or out-of-distribution guarantee. They are not the same schema as the independent `Bundle` API.

Moving the qualified research implementation changes its bound runtime hash. Repository bundles therefore need newly bound manifests, coordinate identities and cluster identity, followed by exact actual old/new replay. The integration harness retains asset bytes and partition thresholds and tests both declared policies, all60 cached raw contexts and17,048 saved assignment-only rows per policy. Existing research qualification and timings are ancestor evidence, not a substitute for that replay. No new latency measurement or default promotion is implied by packaging.

The optional [reference codec](REFERENCE_CODEC.md) encodes only PCA192 reference coordinates; display2, display3, learned96 grouping and their existing identities remain unchanged. Its documentation separates stored coordinate bytes from decoded memory, model assets and any future index, and links the exact CPU integration qualification evidence.

A later [retrieval-to-clustering study](RETRIEVAL_CLUSTERING.md) compares the 50K-fit PCA192 basis with fixed affine192 and MLP192 corrections. Neither prespecified clustering contrast resolves a gain on its exposed development panel. The study does not replace this composition's learned96 partition or its qualification.

The later [native 3D reciprocal-neighbor experiment](NATIVE3_RECIPROCITY.md) did not resolve a gain in its fresh-cohort primary score and does not replace this composition's display weights or cluster bindings.

The later [full-corpus ANN comparison](SAME_PANEL_ANN.md) closed incomplete. Exhaustive retrieval quality and qualified projection arithmetic therefore remain separate from an unestablished full-corpus index-serving advantage.

The [PCA384 retrieval study](PCA384_RETRIEVAL.md) also stopped during evaluator qualification, before scoring. It supplies no higher-dimensional retrieval result or replacement for this composition's PCA192 branch.

The [PCA384 clustering comparison](PCA384_CLUSTERING.md) improves all-query source-neighbor agreement over PCA192 on an exposed panel, with lower resample stability. It does not replace this composition's qualified grouping partition.
