# Global terminal decoding and quantized EVoC arithmetic

**Machine:** GSV  
**Time:** September 17, 2026, late evening EDT.  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/evoc-map-decode-code/root-terminal-review.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/e0-quantized-uint-metric-code/root-terminal-review.json`.

The saved parent-model logits support a global terminal decision rather than only greedy child choices. Root/internal STOP and leaf termination make a normalized distribution across all 936 nodes. Independent propagated log mass and terminal-by-terminal ancestry enumeration agreed across 74.88 million row/node probabilities (four models, calibration/test). Stable ties choose lowest canonical node ID. No retraining, new threshold or test-based selection.

| Parent objective / seed | Greedy exact | Global MAP exact | Changed test rows | Wrong→right | Right→wrong |
| --- | --- | --- | --- | --- | --- |
| Mean /41 |52.96%|53.01%|270|74|69|
| Mean /42 |53.01%|52.96%|253|63|68|
| Sum /41 |52.13%|52.28%|174|46|31|
| Sum /42 |52.53%|52.70%|176|52|35|

All denominators are 10K test rows. Macro recall falls in all four variants. Global MAP improves the model's chosen path probability by construction, but gains in teacher agreement are small/mixed and do not close the flat-model gap. One exposed teacher/split and two assignment seeds, not semantic or inductive confirmation. CPU stage: 6.612976 s; 486 root checks.

Separately, actual CuPy CUDA kernels implement signed int8 inner-product and uint8 binary-Jaccard raw scores.64-row fixtures at 17/64/512 components include zero, signed-extreme, duplicate and bit-disjoint cases.24,576 raw scores match pinned compiled native scalar functions and independent integer/popcount oracle;3,264 actual native leaf records match. Signed int8 reciprocal transforms are exact; uint8 log transforms differ by at most one FP32 ULP with the same finite/NaN/infinity masks. Keep future graph transforms native/CPU if exact upstream graph semantics are required; do not silently widen FP32 adapter guards.

The first stage failed when **our harness** called `fast_bit_jaccard_u64` on 17 bytes, contrary to its documented divisible-by-eight contract. This isnot an upstream bug. Its 18.188950 s remains charged; completed int8 components are partial evidence, not a successful whole stage. An isolated unsigned-only successor adds an actual dispatch-guard control, uses the byte helper for 17 and checks u64 only at 64/512. It passed in 17.682949 s; no int8 cases were rerun. Stage wall time includes native CPU compilation; it does not measure GPU performance.3,569 root checks include 96 new scalar spot checks. Source guard controls: four original plus one new.

Native quantized leaf-record endpoints remain packed float32. The current checks do not qualify large IDs, all producers/allocations/counts/consumers, ANN/forest, the full estimator or semantic quality. Next preparation must preserve int64 endpoints separately from FP32 scores through actual callers. Global MAP decoding and the six assignment arms are complete; do not rerun them as filler.

Published site commit `5439d9ed30a00c1d761418253c639188860aa5f2`: [comparison](http://gsv.local:5194/baseline-comparison.html#evoc-map-decode-followup), [article](http://gsv.local:5194/explorations-baselines-and-combinations). Served hashes and browser paragraph/claim checks pass.
