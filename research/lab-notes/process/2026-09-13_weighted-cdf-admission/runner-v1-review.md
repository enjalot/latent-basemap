# Card086 CDF admission failure: CPU diagnosis and proposed device measurement

No runtime, data, previous receipt, release, ledger or scientific assertion was edited. No GPU diagnostic or recovery was launched. Independent088 remains untouched;089 baseline reuse remains conditional on086valid completion.

The actual frozen sampler constructor was run on the complete30M stored weights and actual endpoints for both arms, using a synthetic2Mx1 node table. This isolates the same CDF code without loading real features/queries or allocating/training a model. No epoch was started. Both graph-file hashes and membership weight-array equality were verified, and every frozen runtime binding matched d64ee7fc.

| CPU observation | all_one | membership |
|---|---:|---:|
| separate FP64 sum |30000000|8000000.007600268|
| cumsum final minus separate sum |0|4.842877388000488e-8|
| terminal residual from1 |0|+5.995204332975845e-15|
| minimum normalized interval |3.333333331578814e-8|0|
| negative interval count / input weight mass |0 /0|0 /0|
| positive zero-width count |0|1577|
| positive zero-width input weight mass |0|4.519693721503429e-8|
| positive zero-width probability |0|5.64961714651196e-15|
| intentional zero weights |0|141|

All weights were finite and nonnegative. CPU long-double summation rounded toFP64 matches the separate torch sum. Actual constructor CDF equals direct `torch.cumsum(w)/float(w.sum())`. Both CPU monotonicity and terminal1e-12 tests pass. Runtime2.456s, peak2232.02MiB,2threads. Receipt `cpu-result.json` preserves exact values and hashes.

The failed CUDA assertion combined monotonicity and terminal residual and emitted neither value. Therefore reduction-order drift is plausible but unproved, and CPU PASS does not identify the failed CUDA branch. CUDA scan block boundaries can also require checking even with nonnegative inputs; do not assume monotonicity from the mathematical sum. No tolerance change follows from this result.

## Minimal proposed device diagnostic, root review required

`diagnose_cdf.py --device cuda` is prepared but NOT executed. It refuses without NEW root `card086-cdf-diagnostic-release.json`, purpose `card086_cdf_diagnostic_only`, matching environment `CARD086_CDF_DIAGNOSTIC_RELEASE_SHA`, all listed source/input hashes and both actual ancestor-owned external flocks. Existing training release cannot authorize it.

Root would schedule it only when both leases are available, independently of088's queue, using an external120s hard service timeout,8GiB host memory/no swap,2threads and globalVRAM<30GiB monitoring. Charge all setup/diagnostic/controller time and retries to the cumulative086 ledger; do not create a new empty ledger. The script requires max_wall_s<=120 and checks elapsed time after each arm, but the external timeout is the hard bound during a native operation. No diagnostic launch is requested of the runner.

It calls the unchanged production DeviceEdgeSampler constructor on actual30M weights/endpoints, synthetic2Mx1 node data, then captures actual device CDF. Report separate booleans and values, without using them as admission:

- finite weights, min/max, zeros, FP64 separate sum and raw cumulative endpoint;
- terminal residual and its absolute value versus the ORIGINAL1e-12 check;
- minimum interval, negative interval count, signed negative interval sum, input weight mass/probability at negative intervals, and first16 offending positions with adjacent CDF values;
- positive zero-width count, input weight mass and normalized probability; intentional zero weights acquiring a nonzero interval;
- exact comparison with a second direct construction using the same device expression, plus source/graph/runtime/version identity.

Output is a new immutable `cuda-result.json`; it is explicitly DIAGNOSTIC_ONLY, not a repaired/preflight PASS. It performs no clamp, terminal renormalization, epsilon floor, sorting, weight deletion, assertion relaxation, epoch draws, optimizer update or model forward. Synthetic node width differs from production feature width; this isolates the CDF constructor operation, not full trainer admission. If the failure does not reproduce, root can consider a separately bounded full-context observation rather than infer recovery.

Only after actual CUDA measurements should root decide whether the problem is terminal normalization, nonmonotonic scan intervals, nondeterminism or another context effect. Any repair needs a separate reviewed identity, preserved prior attempts, unchanged scientific gates and fresh actual-device/full-dose admission. No repair or scientific verdict is proposed here.
