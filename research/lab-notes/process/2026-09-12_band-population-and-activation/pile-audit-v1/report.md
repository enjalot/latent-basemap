# The coordinate pile is an all-off final hidden ReLU

**The exact 88-row pile is a reproducible local collapse in the frozen 12M PCA 2D model.** Its source embeddings and PCA inputs are distinct. All 88 remain distinct through the final hidden affine layer, but every final ReLU unit is off for every row. The final affine output therefore returns its bias exactly. CPU fp32 and fp64 reproduce this behavior; it is not an artifact of saving the coordinates.

This finding explains this particular pile. It does **not** establish that dead activations cause the visible gym connector or global banding. The fixed gym core has active hidden units and two nonzero Jacobian singular values throughout.

![Mechanism and fixed controls](pile-mechanism.png)

## Fixed rows and original projection contract

The panel contains all 88 pile rows, both singleton zero-covariance queries, and 32 nearby nondegenerate controls chosen by stored-map distance before inspecting features or reinference. Controls are disjoint: 16 nearest to the pile coordinate, then eight nearest to each singleton coordinate. They are not source- or encoder-distance-matched controls. The authorized extension adds the existing 48 gym-core and 48 gym-flank rows, with no new selection; those gym rows were originally selected in the 2M head's map, while this derivative audit uses the 12M PCA 2D head.

The stored coordinates are float32 NPY, with shape `(103816750, 2)`. The projection manifest binds the source row layout, exact checkpoint, and PCA model. We recovered source fp16 embeddings using the qualified pool/complement row namespaces, cast them to fp32, applied the saved PCA mean/components, then L2-normalized the PCA result. There is no extra normalization before PCA in this recipe.

The current projector source uses fp32 tensors without autocast and writes float32 coordinates; the saved manifest indicates CUDA execution. Its inspected source hash is provenance, not evidence that the original execution source was pinned. The exact checkpoint and PCA hashes match the completed projection manifest.

## Duplicate embeddings and serialization do not explain the pile

All 88 raw feature rows are unique and finite, with norms from .999979 to 1.000021. Their pairwise Euclidean distances have minimum **.313** and median **.824**; corresponding cosine distances have minimum **.049** and median **.340**. They are not merely bitwise-different copies separated by rounding noise.

All 88 PCA vectors and normalized PCA inputs remain unique. After PCA/L2, pairwise distance has minimum **.265** and median **.773**. Hidden states remain unique through `up.0`, the final hidden affine layer. The loss of distinctness happens exactly at `up.1`, its ReLU.

The identical output is the saved `proj_out.bias`:

```
[6.622735213568376e-07, 7.60537659516558e-08]
```

All pile coordinates reproduce bit-for-bit in CPU fp32. Evaluating one row at a time, using fp64 network arithmetic, recomputing PCA/L2 in fp64, or applying the declared fp16 roundtrip sensitivity to the normalized model input still gives the same constant output. These controls separate this exact pile from output serialization or fp32 arithmetic effects. They do not identify which training choices created the inactive region.

## Numerical margin and local gradient mechanism

For each pile row, take the maximum of its 2,048 final preactivations. Those maxima are all strictly negative:

| Precision | Most negative row maximum | Median row maximum | Closest row maximum to zero |
|---|---:|---:|---:|
|fp32|−5.373e−5|−4.691e−5|−2.504e−5|
|fp64 preprocessing and model|−5.373e−5|−4.691e−5|−2.504e−5|

Every final hidden activation is therefore exactly zero. The explicit `2 × 768` output Jacobian with respect to the normalized PCA model input is also **exactly zero for all 88 rows**. Both singular values are zero. The strict negative margins and network continuity imply a local neighborhood with the same output; we did not estimate that neighborhood's radius.

For an explicit loss formed from only these pile outputs, gradients to all earlier weights/biases and `proj_out.weight` are zero; only `proj_out.bias` receives a gradient. This limits what a loss on these rows alone can change locally. It does **not** make the model irreparable: other training points can update shared parameters and reopen activations. We did not train or modify any model.

Seven of the 88 rows belong to the 12M training draw. The checkpoint records a `device_int8` residency setting, but this audit does not reconstruct the executed training input path or attribute the collapse to quantization. The deployment inference contract is the one reproduced here.

## Nearby controls and the gym band are different

All 32 nearby controls have nonzero input Jacobians and 4–26 active final hidden units. Their largest singular values vary widely, including a few large sensitivities near the pile; these controls are selected by output position and should not be treated as representative of the corpus.

The two singleton zero-covariance queries do not themselves map to the output bias. They have 1 and 19 active final units. Their zero neighborhood covariance comes from their nearest 32 stored map neighbors coinciding, not from a constant output at the singleton query itself. The one-active-unit case is effectively rank one, with a computed singular-value ratio about `6.3e−8` in fp32.

On the exact same 12M PCA 2D model:

| Fixed cohort | Final active units, median [range] | Median sigma1 | Median sigma2 | Median sigma2/sigma1 |
|---|---:|---:|---:|---:|
|Pile, 88|0 [0, 0]|0|0|undefined|
|Near-pile controls, 16|4 [4, 24]|.754|.354|.500|
|Near-singleton controls, 8|5 [5, 26]|.248|.0848|.364|
|Other near-singleton controls, 8|4 [4, 4]|.548|.279|.554|
|Gym core, 48|38 [33, 42]|2.459|.538|.219|
|Gym flanks, 48|38 [37, 40]|1.800|.454|.238|

These are separate medians; a ratio of medians need not equal the median ratio. Singular values are for the model's normalized 768D input space, not the raw 1536D feature space. A separate projection onto the unit-input sphere's tangent plane gives median ratios .213 for gym core and .238 for gym flanks. Every gym row retains two positive singular values. This is local anisotropy, not the pile's rank-zero mechanism, and does not establish why those rows form a visual band.

The same 88 pile IDs have 88 distinct stored coordinates in the 6M PCA 2D head and both PCA 3D twins. Their median pairwise coordinate distances are still only about **.022–.026 native units**, with a few distant rows. Exact equality is specific to this tested 12M 2D head, but the other maps also compress much of this cohort strongly. These different heads are descriptive comparators with different frames and recipes; distinct coordinates alone do not establish good quality.

## Exact architecture for a matched activation experiment

Checkpoint:

`/data/latent-basemap/sandbox/monet-random-dino-12m-pca768/champion-bs16k/model.pt`

SHA256: `7c38430a492a1ff57d83df603d637e28e9c20533759bd3d181c0e5e5c76b7f14`

Architecture: `ResidualBottleneckMLP(input_dim=768, hidden_dim=2048, output_dim=2, num_layers=3, neck_fraction=0.75)`, without batch normalization or dropout. The bottleneck has width 1536 and two residual blocks. The relevant final layers are:

| Module | Operation | Parameter shapes |
|---|---|---|
|`up.0`|Linear 1536 → 2048|weight `(2048,1536)`, bias `(2048,)`|
|`up.1`|ReLU|no parameters|
|`proj_out`|Linear 2048 → 2|weight `(2,2048)`, bias `(2,)`|

The audited architecture copy is `frozen_mlp.py`; `architecture.json` records exact module names and shapes. The natural intervention target is **the final hidden activation**, tested in a separately trained matched arm while retaining the other architecture/training choices and frozen evaluation panels. Changing an already deployed activation without retraining would be a different, uncontrolled intervention; it was not done here. A future arm should measure retrieval, movement, and inactive-region incidence separately, not optimize only the pile count.

## Audit and limits

Independent audit passes **22 checks**, including every source feature row, independently computed NumPy fp64 PCA/L2, an independently reconstructed functional forward pass, exact numerical controls, and input/parameter-gradient canaries. The gym extension separately verifies finite singular values and the Jacobian Frobenius identity. Original and recomputed controls agree closely: maximum stored-versus-CPU coordinate discrepancy is about `1.34e−4`; the pile itself agrees exactly. Sources, matrices, activations, outputs, IDs, Jacobians, and source hashes are retained.

The model audit, independent audit, and gym extension each took seconds, below the 15-minute allowance. Peak RSS stayed below 1 GiB with two CPU threads. No GPU, training, downloads, new weight values, or shared site/runtime edits were used.

This is a local mechanism in one frozen head, not a causal account of its training history or a global band-prevalence estimate. The visible gym connector demonstrably does not share its all-off final-activation state.
