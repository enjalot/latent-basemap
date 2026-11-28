# Card035 — project the confirmed 2M 3D pair and completed 4M pair across the full corpus

Root issues CPU preparation September12 12:52UTC under the current autonomous window. GPU release remains conditional on frozen implementation/canaries/cost and the remaining September13 01:52:44UTC deadline. Cap1800 cumulative GPU-stage seconds, both leases, globalVRAM<30GiB,RSS<32GiB. No training or public default replacement.

## Purpose and fixed models

Card031 confirms the half-strength2M3D kernel on fresh complementary queries relative to250K references. Extend that practical result to an actual103,816,750-row projection and the reference-size study, using the existing Card032900queries and nested references/truth. This measures corpus navigation, not just inference extrapolation or another seed.

Always include the fixed Card018 ordinary2M3D and Card023 half2M3D heads (400K updates each). Their model file SHA256s are a8742682a306bd401aa0c08fc85f12a9628e11119224523b833484e6dc790b33 and cde4a26b385eea214270aca80633e49a54a9d90efa25bf282562b52f016bd6b9. If and only if Card033 BOTH4M/800K arms are strictly execution-valid, include BOTH ordinary4M3D and half4M3D endpoints, regardless of their quality gate. If either4M arm is incomplete, omit both and report why. No partial checkpoint, treatment-only inclusion or outcome-based replacement. Model set and hashes must freeze before035 projection. No new model fitting or tuning on the900queries.

Inputs are original full1536 DINO rawFP16 ->FP32L2; no PCA. Save new full-corpus coordinate arrays in global pool-then-complement ID order, preserving all old arrays. Both members of each pair share input/batch/precision semantics. StrictFP32,TF32off, actual full-corpus query rows used for scoring. Disclose input-space differences when comparing these models with032's existing PCA768 heads; support size/dose/graph differences are not an isolated causal factor.

## Admission and bounded execution

Reuse frozen032 query/reference identities and raw-source size/mtime/inode manifest. Resume binds every model/source/runtime/input/batch identity; coordinate chunks must flush before an atomic progress marker with chunk digests. Re-hash all completed chunks before resuming. No unbounded encoder-array loads. Discard memory-mapped raw pages after copying bounded chunks.

Mandatory actual-device checks on predetermined reference rows: CPU/GPU preprocessing and forward fidelity, correct 3D dimensions/finite coordinates, wrong-row control, uninterrupted/resumed chunk outputs identical, wrong model/input/identity fail closed. Use a declared condition-aware engineering tolerance grounded in retained reference diagnostics; do not silently reuse a2D absolute threshold for a differently scaled3D head or change scientific recall thresholds. Freeze actual forward batch before any035 quality outputs; report it and benchmark that same path. A full-path timing preflight includes raw reads, all admitted heads, host copies, coordinate flush/checkpoint and20%reserve. All103.8M rows for the entire frozen head set must fit1800seconds and remaining wall time. Stop rather than shrink the corpus or omit a valid control after a timing miss. Failed/preflight attempts count toward the same cap.

032GPU completion is required to use its truth; its independent encoder/source audit must PASS before any035 quality interpretation. The035coordinate stream can proceed while that CPU audit runs, but a failure quarantines derived scores and prevents public use. Keep CPU scoring outside the GPU lease.

## Measurements, not an alternative promotion gate

Use exactly032's nested250K/1M/4M/16M/full references, frozen900queries and per-tier full1536encoder15-neighbor truth. ExactFP64 low-D retrieval and expected/min/max boundary ties; fixedB15/50/100/250/500/1000/2000 andB=ceil(.001*Nref). Report equal-nine, natural corpus weights, each source, radius Spearman and paired source-stratified95%intervals for half-minus-ordinary within each available support size. Full-corpus B250 is the primary reported pair contrast, not a newly invented deployment threshold. Report2M-vs4M and PCA-head comparisons as descriptive pipeline comparisons.

Independently audit source/row identity, full-vector low-D distances/tie counts on predetermined queries, saved aggregates and paired intervals. Preserve previous Card018/023/031/033 verdicts. No repeated selection of an intermediate checkpoint, no relaxed failed gate, no global semantic/OOD/band-removal claim from recall alone. The resulting maps are internal comparison artifacts; a public demo decision requires the complete evidence and visual review.

## Preprojection band-mechanism diagnostic

Freeze a read-only final-hidden-preactivation hook for every admitted ordinary/half3D model. Verify the executed architecture is ResidualBottleneckMLP with final `up[0]` linear ->ReLU ->`proj_out` linear. Save the number of positive final-hidden preactivations as uint16 for EVERY global row, alongside coordinates (width must fituint16). Require hooked/unhooked coordinates to be bitwise equal in the actual canary; include this hook, transfer, flush and file hashing in cost/resume admission.

An all-nonpositive final preactivation produces exactly the output bias for this architecture; assert that identity on observed zero rows. Count/fraction and saved global row IDs for this mechanism are descriptive, with later source/thumbnail review after primary measurements. A zero count is uninformative for prevention. This sensor does not detect every constant region, does not equate connecting bands with zero derivatives, and does not alter the model or create a new promotion gate. New matched300K fullD ReLU/Leaky heads both had zero failures on the inspected2048/88 panels, despite Leaky losing recall; the full-corpus counts address the coverage limitation directly.
