# Frozen coarse-teacher latency: prospective advice

**Worth a small matched timing study, behind W, U and closeout.** The 13–14× singleton gap could materially affect a deployment recommendation. It currently compares independent processes and cannot establish an intrinsic dimension cost.

Use one process per source with both frozen coarse-2M teachers resident. Preserve the original calibration1024, batches1/32/256, eight starts and three repeats, balanced alternating dimension order. Keep an uninstrumented full-request pass as the operating-cost anchor; repeat that roster with timings around the existing stages: root/owner nearest-neighbor work, placement preparation including full-layout FP64 conversion, the existing solve, and frame/output work. Retain the already-returned accepted-step/backtrack counts. Do not cache the converted layout or change arithmetic, fitting, lookup rules or iteration policy.

Constructors total56.136s OpenAlex/43.253s MONET; old paired serving stages total78.044s/62.032s. Pricing one full pass plus one instrumented pass as 1.5×[constructors+2×(old stage−constructors)]+30s gives about180s/151s. Two180s whole-stage tasks plus40CPU seconds for publication therefore support prospective ceilings of360GPU-stage/400CPU seconds. This is advice, not a reservation or admission; fresh remaining-scope/deadline accounting must preserve W/U and closeout.

A persisting gap localized to layout conversion or solve/backtracking would support an implementation-specific cost explanation. A disappearing gap would undermine a stable latency ordering from the previous process timings. Neither outcome establishes dimension causality: native fits/layouts differ, both models now coexist in memory, cache/order effects remain, and per-stage synchronization adds overhead. Keep the uninstrumented total authoritative and report simultaneous memory separately.

No numerical work or implementation change was performed. The JSON binds the saved results, receipts and read sources. Actual incremental metadata/publication CPU is self-charged once in the matching accounting record; model/tool overhead and the final accounting-write tail remain unmetered.
