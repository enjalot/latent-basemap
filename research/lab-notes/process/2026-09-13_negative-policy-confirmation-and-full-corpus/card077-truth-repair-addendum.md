# Card077 numerical truth repair before quality scoring

Original FP32 audit FAIL: maximum retained-distance error4.63056e-6 exceeds frozen4e-6; all18full-reference probes and allradiichecks pass. Preserve failed audit and producertruth. Do not relax the tolerance. No model-quality score has run.

Recompute exhaustive250Ktruth inFP64 from the SAME savedFP32-normalized inputvectors, with reference-only measured cost admission and unchanged900s totalcap. Store NEW truth/radius files; originaltruth/radius and all modelcoordinates remain immutable. Update only the downstream truth-file/precision bindings, independently audit allretained distances plus18full-reference probes at unchanged4e-6; ifpass, resume originalqualityscreen. No query redraw/modeltraining/newweights/gatechange. Any alteredneighborIDs are numerical corrections to the same distance definition and reported. Preserve source/release versions.
