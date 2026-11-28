# Does the sparse-prefix timing overstate full-stream cost?

The full-MONET width2048/3D comparison remains unresolved after its original 28,716-second projection forecast exceeded the registered 21,600-second bound. Existing 1M/4M quality and the three completed full-population controls are preserved.

A separate prospective timing diagnostic processes three fixed one-million-row segments of the existing sorted serving stream: early, middle and late, aligned to the original 20,000-row chunks. It uses the same frozen model, CPU-FP32 padded inference, source/PCA, eight threads and order. Calibration forward/reverse coordinates must match the retained projection exactly. No target, ranking or quality outcome is obtained; only timings and checksums are retained.

The new forecast is twice the sum of (a) the larger of the old full source-read time and the worst segment source-read rate extrapolated to all rows and (b) the worst segment inference rate extrapolated to all rows, plus 600 seconds. The original six-hour projection bound remains unchanged. All three segments are retained; the fastest is never selected.

One 1,200-second CPU stage, 24 GiB reserved RAM and 0.01 GiB retained storage bound the diagnostic. It uses zero GPU hours. A failure or over-bound forecast leaves full MONET unresolved. A passing cost result requires a distinct full-execution registration and complete CPU, storage and deadline forecast before any larger run. Shared-host/cache timings are not a latency guarantee or causal speedup claim.

[Original cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/projection-cost.json) · [New registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/capacity-full-monet-stream-timing-v1.json) · [Timing result](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-timing-v1.json)


The diagnostic completed in150.46seconds. The three segments took32.55/32.17/32.46seconds for one million rows of inference and12.31/11.99/11.45seconds of source reads. The forecast still uses the old4,089.20-second full source-read floor, which exceeds the new extrapolation; worst-segment inference contributes3,017.82seconds. Including the unchanged safety factor and allowance gives14,814.04seconds, below21,600.

This supports a different cost model for this observed environment. It does not establish why the older partial projection was slower: cache, order and host load remain possible causes. A separately registered seven-stage execution now reserves the original projection/score bounds before launch. It computes no new fits and retains the original cost-limited attempt and closure. Source-stream, all query coordinates and the complete4Mcoordinate prefix must match retained evidence before full-population scores are accepted. [Successor registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/capacity-full-monet-stream-execution-v2.json).
