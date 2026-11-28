# Negative-policy confirmation passes at 2M; 4M misses radius retention

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card076-scoring/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card077-confirmation/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card078-full/`. [Protocols, sources, original failure and corrected receipts](2026-09-13_negative-policy-confirmation-and-full-corpus/).

## Card076: neighborhood gain transfers, combined gate fails

The 4M uniform-negative continuation improves inverse-K R_NX AUC over its matched ranked control by **0.01320089**, paired 95% CI **[0.01081899, 0.01568977]**. However, local-radius Spearman falls from the original parent's **0.642297** to **0.627352**, a **0.014945** loss beyond the frozen 0.01 margin. That is the sole failed gate. Its secondary interval is [-0.021795, -0.007530]; do not turn a point-margin failure into a claim that the whole interval exceeds the margin. The ranked continuation already reaches only 0.628293; uniform versus ranked radius difference is -0.000941, with interval [-0.006109, 0.004296]. This does not isolate the cause.

B250 is 0.757565 original / 0.774091 ranked / 0.775258 uniform. Trustworthiness@15 is 0.843811 / 0.836946 / 0.855716. Thus useful neighborhood gains coexist with a scale-retention failure. All 1,467 independent numerical checks pass, exact 40K successful updates validated. Exclusive GPU occupancy **827.430 seconds**, below 2,400. Original053/037 failures remain unchanged; no promotion.

## Card077: fixed 2M candidate passes new-query confirmation

On 10,800 newly reserved query IDs, uniform-minus-ranked R_NX AUC is **0.01348106**, paired 95% CI **[0.01113681, 0.01582994]**. All 27 unchanged gates pass. AUC original/ranked/uniform is 0.278688 / 0.275114 / 0.288595; B250 is 0.752290 / 0.765852 / 0.767426. Radius Spearman is 0.644569 / 0.643130 / 0.646592. Its uniform-minus-ranked interval [-0.001744, 0.008772] does not establish a radius improvement. Independent quality audit **1,474 checks PASS**.

This confirms across queries, not training seeds; same fixed trained pair, original250K reference, explicit recorded support exclusions, prior whole-corpus coordinate/reference exposure allowed. The intervention includes sampler support, base-negative multiplier and RNG changes. All guards remain point margins, not guaranteed noninferiority across training runs. No public default replaced.

### Encoder numerical correction before any quality score

The first encoder audit failed: retained squared-distance error **4.63056e-6** exceeded the frozen **4e-6** tolerance. Stop and original receipts/sources preserved. Exhaustive FP64 truth was recomputed on the **same saved FP32 normalized inputs**, without renormalization or changing model outputs, query draw, tolerance or gates. One of 10,800 top15 neighbor sets changed. The corrected retained-distance/radius audit and 18 exhaustive CPU query checks passed before quality scoring. Corrected truth and radius have new filenames and bound hashes; original GPU output remains intact. GPU projection/truth plus repair totaled **18.337 seconds**, below 900; CPU auditing/scoring is separate.

## Card078: full-reference deployment-density diagnostic launched

After the new-query pass, root admitted the fixed073 ranked and075 uniform 2M heads over all **103,816,750** DINO rows. Reuse the audited023 parent full coordinates/counts from035; no redundant parent projection, training or re-embedding. This follows the 2M confirmation; it does not promote the failed4M follow-up.

The fixed900 queries from032 are excluded from all nested reference tiers (250K/1M/4M/16M/103,815,850). Reuse each tier's independently audited exhaustive encoder truth. Report fixed inspection budgets and a fixed0.1% reference fraction separately, exact tie-aware recall, source-balanced and natural weights, local-radius correlation and all-inactive output census. Primary descriptive full-reference B250 contrasts are uniform-minus-ranked and uniform-minus-original with paired intervals. No new promotion gate; previously exposed900 queries measure density effects, not another fresh confirmation.

CPU instrument/source/layout readiness and a three-head/five-tier auditor fixture pass **1,184 checks**; a hash-consistent false recall is rejected by independent distances. GPU buffered-copy equivalence, FP64 reference fidelity and stream-resume checks pass. Measured complete-run estimate **1,302.89 seconds including reserve**, below the **2,400-second** card cap. Both GPU leases; strict FP32 inner256 batches/TF32 off; actual global VRAM about1.26GiB, peak process RSS2.8GiB at admission, service cap32GiB. Raw chunks must match032 byte hashes, including the source boundary. Atomic resumable stream and frozen source/selection hashes. Separate bounded CPU score/audit automatically follows, with native terminal notifications; no public replacement.

The delayed08:42 idle notice predates076 completion. The later real pause was the077 numerical audit repair and078 readiness work; it is logged, not filled with duplicate training. Owner authority remains through23:50:55UTC. [Live measurement article](http://gsv.local:5194/explorations-measuring-quality).

Article update committed locally as `21439a5`; source archived here because the article project has no remote. Production build and native URL/reload checks at1100/400/320px PASS with no overflow or JavaScript errors. Root current queue/monitor reconciliation is archived alongside the receipts.
