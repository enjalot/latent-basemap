# Matched graph/start layout engine comparison

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-layout-fullsize-rounding/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-layout-score-attempt1/`; http://gsv.local:5194/baseline-comparison.html?maps=matched


The next experiment asks whether the layout engines behave differently when given the same graph and effective starting coordinates. We ran three fresh native 3D layouts for 200 epochs: modern upstream, compatibility upstream, and cuML with serial epochs explicitly enabled. All use the same ordered two million DINO vectors. The shared start is derived from one frozen random initialization; it does not use each library’s default initialization procedure.

[Compare the three matched maps](http://gsv.local:5194/baseline-comparison.html?maps=matched) with the same Procrustes, flat-view and linked-flashlight controls. The five baseline recipes remain available as a separate preset on that page.

| Layout engine, shared graph and start | Recall B250 ↑ | Panel AUC ↑ | Direct distance ratio ↓ | Scale-fitted stress ↓ | Local-radius correlation ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Modern upstream | 60.30% | 0.1819 | 1.3315 | 0.4095 | 0.5371 |
| Compatibility upstream | **63.64%** | 0.2369 | **1.2816** | **0.4061** | 0.5981 |
| cuML, serial layout | 63.13% | **0.2394** | 1.2851 | 0.4064 | **0.6026** |

Under this common start, modern upstream has lower B250 recall than compatibility by **3.35 percentage points**, with a paired 95% interval of **−4.55 to −2.26 points**. Its difference from cuML is **−2.83 points**, with an interval of **−4.01 to −1.73**. The modern-versus-comparison intervals are also negative at every other registered recall budget. Its panel AUC is lower by **0.05496** versus compatibility and **0.05748** versus cuML; both intervals exclude zero.

Compatibility and cuML are closer on these two measurements. Compatibility’s B250 difference from cuML is **+0.52 points**, with an interval of **−0.39 to +1.39**. Its panel AUC difference is **−0.00252**, with an interval of **−0.00531 to +0.00033**. Those intervals do not establish equivalence.

This is a comparison of complete layout engines under a particular shared start. Modern and compatibility modes also differ in negative sampling, clipping, schedules and update ordering. The experiment does not isolate Adam, and it does not establish that modern upstream’s full default recipe is worse. A useful follow-up is to cross initialization with engine: give every engine the same frozen recursive start and compare that with the current common random-start condition.

The graph retains its original directed FP32 weights. Its reverse edges are structurally symmetric but can differ by one ULP; the reviewed gate preserves those bytes and verifies identical pruning masks. It does not average the graph into a new one. Upstream optimizer-entry inputs were directly observed; cuML combines observed API inputs with pinned source inference, without claiming a direct C++ optimizer-entry capture.

The independent numerical audit passed **135,298 checks**, followed by **26 root receipt and coverage checks**. All 39 paired metric entries across the three comparisons are retained. The instrument uses 900 fitted queries against 1,999,100 references, excluding every query row, and a separate 1,800-point panel. Intervals use 2,000 source-stratified resamples and remain unadjusted development comparisons of fixed realized maps. Compatibility is nondeterministic; query intervals do not measure that training-run variation. No promotion, held-out or universal-winner claim follows.

## Execution and accounting evidence

All three fresh 200-epoch layouts completed. Modern CPU stage charged129.10s, compatibility96.11s, cuML GPU-stage occupancy63.46s. These are stage occupancy costs with different import/controller work, not a clean optimizer speed benchmark. Failed exact-symmetry graph gate39.41s and diagnostic/repair work remain charged. The corrected graph preserves original directed FP32 values and uses archived exact statistics plus max1ULP and exact mask/subset proofs.

The score pipeline measured pilot67.401766s and projected cumulative1493.809437/1800 before the full repeat. Final score/audit service outer690.32s and root1.553004s reconciled; scoring bucket727.358970s at root terminal with no holds. This is CPU work, separate from GPU-stage accounting. Later interpretation/publication costs remain in the same score bucket. Initial browser launch failed because user systemd resolved Node18; a separate browser-only run pinned Node24 and passed49checks. Prior export/installation were retained; no numerical score rerun.

Root release: `2f73e40c5177d81f719e53d3ac0f9f7d3f6b85c23ccad6e9a7fe3f0f6f77a9c6`. Result: `1389e999838f544d7756a938eb9b889429e8eb48d1fe281fe43ca357fc2f0b48`. Array archive: `e8d7df9b834de64219e4d09b12ddd9a8efd90b7c4de611378f0d8264ba671729`. Independent audit: `79ffdb6ad3dac6a054227c668d1525e17c5dade0d2c8c9a26295c1a5f9ac3605`.

Read-only source planning for a common recursive-start follow-up is assigned; there is no new allocation or automatic launch. Owner authority continues through2026-09-15T11:52:32Z. This closes this comparison, not the research window.
