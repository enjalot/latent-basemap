# Card086 — directed membership sampling: no promotion

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card086-scoring/`; [archived result and audit](2026-09-13_directed-membership-result/); [live measurement article](http://gsv.local:5194/explorations-measuring-quality).

**Audited result, September 13, 2026.** Sampling stronger directed graph memberships more often did not demonstrate the registered quality improvement in this continuation test. The multiscale inverse-k R_NX AUC gain versus equally weighted replacement sampling was **+0.000473**, paired95% interval **[-0.001298,+0.002219]**, below the required +0.005 and with no established positive direction. Every registered retention guard passed against all three controls. The original thresholds remain unchanged.

| Measure | Equal-weight replacement | Directed membership |
| --- | ---: | ---: |
| R_NX AUC | 0.290385 | 0.290858 |
| Equal-nine-source B250 recall | 0.773981 | 0.774074 |
| Equal-nine-source B2000 recall | 0.868172 | 0.867636 |
| Encoder/map radius Spearman | 0.644457 | 0.640234 |
| Continuity k15 | 0.874108 | 0.874209 |

Both arms began at the same original023 half-scale3D endpoint and received60,000 successful updates at constant1e-4. They used the same original2M×15 ordered graph, binary labels, replacement sampler and uniform nonself negative recipe. Only the positive membership weights differed. Actual attempted batches were60,021 and60,023 because of21 and23 AMP skips. No nonfinite-loss/model-gradient skips occurred. The numerical CDF and count-once observer repairs were validated before production; failures and costs remain preserved.

The equal-weight replacement control versus historical075 permutation finish had AUC difference-0.001106, paired95% interval[-0.002935,+0.000723]. That descriptive comparison does not establish equivalence or replace the primary contrast.

The independent audit passed1,959 checks, including all1,800 co-ranking AUCs, tie-aware trustworthiness/continuity, both primary interval endpoints, source/decile summaries and all quality gates. It also checked direct full250K distances for18 fixed queries per head at six budgets and historical coordinate identity. It did not repeat neural inference/training or independently reproduce secondary local confidence intervals.

This is a single-initialization continuation screen using10,660 exposed development queries,250K references and an1,800-query geometry panel. It does not rule out other membership laws, fresh training, other graphs or full-corpus effects, and supplies no causal explanation for visible bands. No public default is replaced.

Charged GPU occupancy was2,536.663 seconds of3,600, including all prior failed attempts and setup. CPU scoring is recorded separately. Card088 continues with a different question—adding positive-pair support outside the original15—while Card089 tests reciprocal membership against an equal-count rank control. Neither assumes a benefit from this negative result.

### 19:52 UTC — separate claims review closed

The runner completed a read-only 14-check review of the final report, score/audit hash chain, rounded metrics, dose/skip counts, costs and claim limits. It found no claim defect. This supplements the root 1,959-check numerical audit; it does not repeat scoring or constitute another experimental replication. Receipt: `gsv:/data/latent-basemap/sandbox/overseer-codex/card086-runner-final-claim-review.json`.
