# Card020 — does more optimization rescue compact L1 fidelity?

Issued September12,2026,04:28UTC under owner autonomous authority ending September13,01:52:44UTC. One compact L1 continuation, GPU-stage cap300seconds including canary/setup/retries/checkpoints. Queue after019 before018 if ready. No new embeddings, graph, prior, architecture, precision or optimizer/LR sweep. CPU preparation/scoring concurrent. Root owns launch.

## Evidence

Card016 passed1001independent checks. CompactL1 B250=.51284 versus teacher.75225, while achieving6.37× model-only throughput and15.74% of teacher parameters. It fails original compression and frame gates. DevMAE falls.01964→.01098→.00838→.00732 at1K/5K/10K/20K; the finaldoubling still improves12.7%. This justifies a short optimization-dose test, not a claim that80K will recover quality or that capacity is adequate. The density prior is negative in this recipe and is not repeated.

## Fixed continuation

Start from the exact Card016 compact_l1 step20K checkpoint, retaining model, Adam moments/stepcounts, global/local samplingRNG, constantLR.001, originalnormalizednative-coordinate targets, original950Kfit/50Kdev split and input precision. Train to exactly80K cumulative successful updates (+60K). Save genuine40K/80K checkpoints and endpoint, with cumulative20K origin and incremental60K clearly distinct in stats/ledger.

Explicit one-time parent admission migration must bind parent checkpointSHA, data/teacher/init hashes, optimizer/RNG identity, source runtime, starting20K and total80K. Subsequent resume must reject changedparent/config/data/dose. Do not silently accept arbitrary checkpointidentity. Require a real device twin from the20K parent, with a midpoint resumed endpoint exactly matching uninterrupted continuation. Require finite learnedparameters, checkpointpayloads, exactstepcounts, endpoint==80Kcheckpoint, freshness and isolated runtime; preserve failed attempts. Both GPU locks,globalVRAM<30GiB,RSS<48GiB; this compact model uses~3GiB in016. If measured cost does notfit300seconds, stop admission without reducingdose.

## Scoring and decision

Use the unchanged Card016 evaluator: original250Kreference, allnine querycohorts, symmetric normalizedFP32inputs, fixed1800continuitypanel and encoder-radius deciles, originalteacher nativeframe/RMS33.6717. Compare frozen teacher, parent20K,40K and80K. Original compression gate remains:≥2× model-onlythroughput,≤30%parameters, equal-nine B250/B2000loss≤.005,eachsource≤.01,sparse8–10mean≤.005,eachsparsedecile≤.01,continuityloss≤.005 relative teacher. Framegate separately requiresnative mean≤.01,p99≤.05. The original architecture/precision benchmark is inherited with its explicitmodel-onlyscope; no claim of measured100Mend-to-endspeed.

80K is the sole fixed finalcandidate.40K is a curve diagnostic, not a post-hoc alternate promoted endpoint. Report native movement, per-source/decile quality, devMAE and pairedsource-stratified intervals. If80Kstillfails, keepfailurehonest and inspect the retrieval/errorcurve before any additionalallocation; do notinfer acapacitylimit from this one dose. Fresh reserve10K remainsclosed. A pass is a practicalcompressioncandidate requiringlargerprojectionvalidation, not an all-pointsqualityguarantee.
