# Card091: prospective production-reader preflight correction

Root decision at 2026-09-13T22:26 UTC, before any reading/projection of the six added probe locations. This is a resource-implementation correction after a preserved admission failure, not a scientific or allocation change.

The original full-path preflight stopped at 6069.482203 seconds: max of six windows ×3169 remaining chunks ×1.2 +240. Its sparse `raw(arange)` reader used indexed gathering and MADV_RANDOM, whereas production uses contiguous slice/copy and MADV_DONTNEED. The original cost remains valid evidence for that measured path. CPU comparison and the separate synchronized GPU phase profiler prove bitwise inputs/coordinates/counts across the two readers on those six locations, but warm/uncontrolled cache and different concurrent CPU activity prevent attributing the old1.5s windows to one cause. New synchronized timings are not admission estimates.

The isolated revision must use one contiguous slice/copy/DONTNEED helper in both production and preflight. Sparse fidelity/benchmark reads stay unchanged. Model parameters, FP32 arithmetic, TF32-off policy, inner256 batches, selected buffered projector, all eight outputs, checkpoint durability/history, per-chunk resource checks and parent supervision remain unchanged.

The next actual admission measures ALL TWELVE full-path windows in this fixed order:

1. Original: 0,32768,20344847,39344847,103751214,103783982.
2. Additional: 1000000,5000000,10000000,15000000,59344847,79344847.

Every window has32768 rows and stays within one raw source. The six additional regions must not be read by CPU readiness checks before the device preflight; readiness uses synthetic arrays/boundaries only. They are disjoint from the original windows. This does not guarantee a cold OS cache and no global cache eviction is authorized. No location is omitted, reordered adaptively or selected from timing/quality outcomes.

Admission remains the maximum of all twelve windows × exact remaining chunk count ×1.2 +240, plus actual cumulative charged preparation. Retain3600 total GPU seconds, the single1200 CPU budget including prior preparation/probes,32GiB GPU tree/16GiB CPU/no-swap partition, global VRAM<30GiB and hard23:50:55 UTC deadline with the complete CPU reserve. No favorable repeat-until-pass, smaller corpus, subset of heads, changed metric or threshold is authorized.

Preserve failed attempt outputs/release/preflight and profiler receipts. Regenerate the same four canonical090 endpoint selection under the new isolated runtime; bind this addendum hash in selection and root release. Same-device original090 loader, FP64 coordinate bound, activation bit-identity, checkpoint resume/identity and new measured full-dose admission are all required again. Root retains the existing scorer/auditor and full-reference quality protocol unchanged. A second admission miss stops this repair path; any different experiment requires a separately reasoned prospective decision.

Card090's scientific result is already known (seed43 misses the .01 practical gain, seed44 passes), but ALL FOUR heads remain included independent of that result. No new promotion claim follows from this engineering work.
