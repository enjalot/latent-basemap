# Card032 preflight receipt serialization repair

2026-09-12 12:48UTC. Device/PCA/historical-row/resume/encoder canaries passed. The preflight comparison returned numpy.bool_, which the strict JSON serializer rejected before full-corpus allocation/streaming. Explicitly cast that one decision to Python bool. No precision, cost threshold, query, model, reference tier or cap changes. Original source/release/execution and log are preserved;3.769s charged. Retry must redo canary and measured preflight within remaining3600s. No full-corpus score exists.
