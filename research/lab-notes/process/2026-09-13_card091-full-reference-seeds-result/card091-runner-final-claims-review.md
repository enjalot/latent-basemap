# Card091 numerical/claim review

Read-only review at 2026-09-13T23:19:21.060623+00:00. **Persisted numerical claims are consistent; descriptive result, no promotion decision.** No scoring, bootstrap, arrays, model forwards or checkpoint scans performed.

Full-reference B250 uniform-minus-ranked:

| Continuation seed | Difference | Descriptive paired95% query interval |
|---|---:|---|
|43|−.00451852|[−.01059630,+.00148333]|
|44|−.00348148|[−.00948148,+.00274074]|

Both observed differences are negative; both intervals include zero. Neither established superiority, established inferiority nor equivalence follows. The observed two-seed mean−.004 and range[−.00451852,−.00348148] are descriptive summaries, not a training-seed population interval. Historical42's positive+.00318519 full-reference difference also has an interval crossing zero and remains context only; no pooling or best-seed selection.

Full-reference B250 recall is .08288889/.07837037 for ranked43/uniform43 and .08311111/.07962963 for ranked44/uniform44. At250K it is .76170370/.76274074 and .76081481/.76318519. Tight-budget coverage is low at full density for all four valid endpoints. Tier-specific encoder truth changes with reference population; these curves do not isolate competition with fixed truth. At the full0.1% budget (103816 inspections), recalls .84911111/.85000000 and .84600000/.85081481 answer a much larger-workload question; their same-seed contrasts also have intervals crossing zero.

All four valid090 endpoints were included regardless of090 scientific PASS. This is900 already-exposed queries, two continuation seeds from one fixed parent, retained FP32 encoder truth and fixed reference/exclusion contracts—not new initialization, new queries, exhaustiveFP64 truth, semantic validation or full seed-population robustness. Inactive-output counts concern one exact mechanism, not band prevalence.

Audit receipt: **11290 checks PASS**, matching score hash. Scope is all persisted summary arithmetic and two independent per-seed bootstrap streams; complete coordinate-distance/tie rankings for3 predetermined queries/head at5tiers; activation summaries; original090 FP64 CPU forward at25 fixed rows/head. It is not repeated exhaustive900-query map ranking or all-corpus forward certification. Score status remains its preserved producer `SCORED_AUDIT_PENDING`; canonical CPU terminal is `SCORED_AUDITED`, so that preserved intermediate label is not an unresolved audit failure.

Exact sources:
- `/data/latent-basemap/sandbox/overseer-codex/card091-score.json` SHA `0100fe69e1915634a29cd9cad2317d433f122a1070b0647c7e6a53daf590bd51`.
- `/data/latent-basemap/sandbox/overseer-codex/card091-full/coordinate-independent-audit.json` SHA `0bc7cd80dcb498fe3800ce323aefb73c8a963365c16f340064787645b9185f18`.
- `/data/latent-basemap/sandbox/overseer-codex/card091-cpu-execution.json` SHA `098e75fa99a037c817e4f8a4fbdbfb475d1ad9901af1ac079c65d57bc586b0d4`.
- Accounting snapshot `/data/latent-basemap/sandbox/overseer-codex/final-window-accounting/final-snapshot.json` SHA `569e8caa98798836aced01778780c25b8725a3bd006aef5e52e1c5d0657b7641`; separately labeled GPU occupancy and CPU clock, no new ledger debit.
