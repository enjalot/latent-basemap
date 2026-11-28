# Fixed-parent continuation seed replication — Card090 preparation

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card090-root-cpu-scope.json`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card090-continuation-seeds.md`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card090-quality-prereg.md`.

At19:58UTC root assigned CPU preparation for four new matched continuations: ranked/uniform at seeds43 and44, counterbalanced order, original0232M half-scale3D parent,60K successful updates at1e-4 each. The bounded inventory contains15 matching2M60K continuations, allseed42; root verified all43 inventory manifest hashes and matching identity fields. Older Jina/MiniLM seed studies are distinct. This is not an exhaustive absence claim.

The scientific question is whether the complete075 uniform-negative-policy improvement recurs across continuation RNG seeds conditional on this fixed parent. Ranking removal also changes base weighting and RNG consumption. Original073/075 core/sampler semantics stay fixed; no CDF/observer transplant. Each new pair must pass the original27 gates independently,54conjunctive checks total. Query bootstrap intervals remain conditional on each trained pair; no query pooling as extra training replicates. Historical42 remains context, not a new replicate.

Primary-method check: Bouthillier et al., *Accounting for Variance in Machine Learning Benchmarks*, MLSys2021, Appendix C.1–C.3, motivates pairing runs and distinguishing variation in data, initialization, stochastic operations and hyperparameters. Our narrower fixed-parent two-seed check does not implement broad benchmark inference. [Primary paper](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf).

Planning ceilings6500GPU-occupancy seconds,1400per production arm,900shared, plus1800wallseconds reserved forCPUscoring/audit before23:50:55. These are not measured admission. Same-device historical compatibility, current production-path resume/identity canaries, full2M timing and all-four-arm settled budget/deadline admission remain mandatory. Root owns the scorer and release; runner prepares isolated wrappers onCPU while088trains and089is queued. NoGPUrelease exists for090.

### 20:05 UTC — root scorer and independent auditor drafted

The CPU scorer now projects the four new heads plus the fixed parent through the existing instrument, retaining separate paired intervals and54conjunctive gates. Nine synthetic decision controls passed, including a failure at only one seed, a source-specific loss, parent-only loss, missing seed and nonfinite rejection. The independent auditor recomputes co-ranking AUC, trustworthiness/continuity, primary intervals and all gates without importing the scorer aggregation; five synthetic tie/row-permutation controls passed. No new090 model was scored. Runner interface verification, final release/input binding and measured four-arm admission remain pending. Artifacts: `gsv:/data/latent-basemap/sandbox/overseer-codex/card090-root-scoring-draft.json`.

### 20:21 UTC — conditional release and durable successor queue

Root reviewed frozen runtime c443c1b / f91697b5, all107 baseline model/sampler Python files byte-identical to073/075,61 runner CPU checks and actual retained epoch2 payloads. Ranked073 retained step36618; uniform075 retained step36619, each used at its own saved position. Root completion handoff21 controls passed: all snapshots/retained checkpoints bound, exact filename-set checks, changed release rejection, and one1800-second budget spanning input freeze, scoring and audit. Both stage scripts share remaining time rather than each receiving1800seconds.

Release c9433ee3 binds1396 files and queues090 after089 under both external flocks, with6500/1400per-arm/900shared/1800CPU-reserve limits unchanged. Actual device historical replay, four-arm MID/EPOCH canaries and full2M timing remain prerequisites for production; CPU review is not device admission. Runtime branch `card090-cpu` was pushed at c443c1b. Root queue receipt: `gsv:/data/latent-basemap/sandbox/overseer-codex/card090-root-queue.json`. No090GPU stage had launched at this entry.
