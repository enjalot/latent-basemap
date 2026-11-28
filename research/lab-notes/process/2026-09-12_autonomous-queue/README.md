# Adaptive queue at 04:50 UTC, September 12

Owner authority runs through September13 01:52:44UTC. This directory archives plans and CPU scoring instruments; runtime training implementations live on separate latent-basemap branches.

- Card018: scale the positive 300K 3D local-radius result to two matched 2M/400K heads. Cap5hours; actual graph device canary and measured throughput admission before production. Runtime branch `basemap-100m/card018-scale2m`; final revision pending checkpoint-validator hardening.
- Card019: replace only the final ReLU with fixed-slope .01 LeakyReLU, against matched ordinary continuation. Tests a proven88-image exact collapse, primarily fireworks, using a frozen tie-aware B15 metric and common-cohort guards. Runtime85735a0 on `basemap-100m/card019-activation`; training active at this archive time.
- Card020: continue the compact L1 head from20K to80K steps with its original Adam/RNG state. Original compression and frame gates remain;80K is the sole selected endpoint. Cap300seconds; runtimeef43bcd on `basemap-100m/card020-l1-continuation`.

Durable queue:019 ->020 ->018. CPU scoring runs separately after each completion. No result is implied by readiness. All fixed development instruments exclude the fresh reserved10K confirmation set, which remains unopened. The optimizer-decay note is a CPU observation and an unallocated lead, not a causal finding or a training authorization.
