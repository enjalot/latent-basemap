# Card030: a fresh-training activation comparison

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/card030-code/`, pushed commit98575ad on `basemap-100m/card030-fresh-activation`; [prospective plan](2026-09-12_autonomous-24h-followups/card030-fresh-final-activation.md), [release](2026-09-12_autonomous-24h-followups/card030-launch-release.json).

The failed Card019 continuation does not settle whether a map trained from the start with a small negative slope in its final hidden layer would learn better neighborhoods. Card030 compares fresh ReLU and final-LeakyReLU(.01) heads with exactly the same original300K full-D data/graph, initialization and60000 successful updates. It changes neither parameter count nor the number of inference forwards. Earlier selected inactive regions motivate the question; the coherent gym connector is a different mechanism.

Twenty-two CPU activation/save-load/default-equivalence/checkpoint-schema checks and11 scorer checks pass. The existing validated activation hook is reused without a new core edit. A real GPU resume twin and measured two-arm cost admission still precede training. The cap is3600 GPU-stage seconds including preparation, with1500 seconds per arm and the existing hard window end. No dose reduction or slope tuning is admitted.

The primary criterion is equal-nine B250 improvement of at least.005 over the new matched ReLU head, with a positive source-stratified paired interval. Both matched and historical Card013 controls must pass all source, sparse-decile, B2000 and continuity guards. Duplicate-output and local-shape diagnostics are secondary; fewer identical outputs cannot substitute for useful neighborhood quality. No fresh confirmation or global-band-removal claim follows from this pilot.

Queue: after Card029 fresh bounded-update confirmation. CPU implementation/scoring overlaps the current GPU sequence. This is a hypothesis about the existing mapping recipe, not a reproduction or consequence of the dying-ReLU/PReLU literature; see literature note0252 and the primary sources linked in the plan.
