# Neural recursive-coordinate warmup: fitted gain does not transfer

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card098-combined-root-interpretation.json`; `gsv:/data/latent-basemap/sandbox/card098-train/`; http://gsv.local:5194/baseline-comparison.html?maps=card098

Two fresh seed42 neural heads share the same untrained parent. The control receives 20K successful graph updates; treatment receives 20K successful SmoothL1 updates fitting centered native recursive pre-final coordinates. Both reset optimizer/scaler/common RNG, retaining learned weights, then receive 60K common graph updates. Counts match successful updates, not compute/examples. Original midpoint/epoch/resume and phase-reset checks passed; full genuine epoch checkpoints remain archived. Both final endpoints and all three projection populations passed provenance/fidelity checks.

| Population | Graph B250 | Coordinate B250 | Paired effect in pp | Unadjusted 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Fitted | 45.79% | 47.55% | +1.7630 | [0.3185, 3.2519] |
| Held-out development | 74.70% | 73.64% | −1.0595 | [−1.3922, −0.7151] |

Fitted: 900 queries excluded from 1,999,100 references, 1800 panel points, five sources. Held-out: 10660 queries, 250K references, 1800 panel points, nine sources. Absolute recall across populations is not a generalization-gap measurement because reference populations differ. Within-population paired effects show reversal. Held-out B50–B2000 intervals are all negative, B15 crosses zero; panel AUC/overlap/trustworthiness decline, continuity improves. Fitted stress improves; held-out stress crosses zero. Fixed student seed and teacher initialization, unadjusted development intervals, no seed-population/promotion/equivalence claim. Recorded-IP15 held-out distance reference is not a certified normalized oracle.

Audits: 55,401 fitted and 462,945 held-out checks, zero inherited map checks. Both outer CPU settlements complete with no remaining study holds. Fitted CPU stage 712.243760634s; held-out 1549.703387935s. Training GPU stages 1348.68s and 1152.23s; projection 77.17s, separately accounted. Full actual root preparation charges include a preserved 181.445019s overrun of the 4000s root bucket; a separate prospective 1800s CPU closeout allowance covers publication, without rewriting history or active scoring caps.

Fitted raw result SHA `4994329a8c124cbac8edd3a56fea0fbc792d0fcd2e8fabed1396d934c559b749`; held-out `044d0682fe804bef7ec5696bced28ebcf9f46b24ca1aa25e6b3761b58f602e4d`. The fitted raw producer retained stale schedule-flag/no-transform/pending-audit prose. It is preserved unchanged; root interpretation explicitly supersedes those narrative fields. Held-out scope wording is current.

Publication adds two full2M maps, original coordinate downloads, full-row Procrustes, linked flat/3D views and flashlight, plus all 26 paired metric fields across both populations. Browser verification: 137 checks passed, including exact rendered values and intervals, full2M loading and preserved five-baseline cuML view. Receipts: `gsv:/data/latent-basemap/sandbox/overseer-codex/card098-visual-review/browser-controls.json` and `gsv:/data/latent-basemap/sandbox/overseer-codex/card098-visual-publication.json`.

Next hypothesis: transfer local relationships rather than absolute coordinates. This is not yet implemented or admitted; it requires a prospective objective, same-parent/control replay proof, fixed dose and complete held-out scoring budget. Current evidence does not justify a checkpoint promotion or an optimal-recipe claim.
