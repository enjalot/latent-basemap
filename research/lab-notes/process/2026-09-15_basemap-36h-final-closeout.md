# Basemap research window: final summary, September 15, 2026

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/research-window-final-closeout-20260915.json`; http://gsv.local:5194/baseline-comparison.html

The research produced real improvements and clearer tradeoffs. It did not establish that the first neural recipe was optimal, or select a replacement that wins every metric. The authorized 36-hour window closed at 11:52:32 UTC on September 15. All admitted research jobs are terminal; both leases were free at the deadline.

## What changed our understanding

1. **The early ceiling claim was unsupported.** Historical truth/self handling and incomplete execution provenance limited the old headline comparison. A particular UMAP baseline is not an upper bound. Several neural adaptations were also not faithful tests of upstream mechanisms.
2. **Combinations can help even when a promotion guard fails.** The matched negative-policy/positive-support experiment found that broader support behaves differently under ranked versus uniform negatives. Fresh half-scale plus uniform training improved panel AUC and radius preservation, but did not establish an extra AUC interaction or universally better recall. Full-corpus followup retained these limits.
3. **Native UMAP and cuML are strong, distinct baselines.** On the matched 2M fitted population, upstream B250 was 66.07%, versus 56.16% for neural uniform finish. On the separate held-out instrument, neural uniform finish was 77.45%, upstream default 72.51%, and cuML 74.34%. cuML instead led all controls at B15 and B2000. Absolute fitted and held-out scores are not a generalization-gap measurement because their reference/query populations differ.
4. **Recursive initialization is a useful ingredient for modern upstream.** Under matched graph/start experiments, its B250 benefit repeated in two fresh seed blocks: +4.51 and +6.64 percentage points, with positive paired query intervals. The advantage did not extend to every global/rank metric. These are two realized blocks, not confidence intervals over training seeds or an isolated Adam claim.
5. **Direct neural coordinate transfer did not reproduce that held-out benefit.** Card098 gave one fresh neural head coordinate warmup and the other graph warmup, then identical common graph training. Fitted B250 improved +1.763 points, but held-out B250 declined −1.059 points. Held-out panel AUC and trustworthiness also declined. Both audits passed. A post hoc same-five-source summary remains negative, so the reversal is not solely the four additional held-out source labels.
6. **We fixed practical baseline evaluation obstacles.** Full-size compact persistence and fresh-process transform replay replaced failure-prone giant pickle paths, while preserving explicit endpoint identity and default versus local-RNG-fixed transform labels. Those failures were engineering/accounting events, not failed scientific hypotheses. Native cuML remains separate from any proposed port of upstream improvements.

## What is available

The comparison page has the five original baseline maps including cuML, matched-engine and recursive-start presets, two replication blocks, the native schedule comparison and the neural warmup pair. All maps use common IDs, optional full-row Procrustes alignment, linked flashlight and flat views of the same 3D coordinates. Metrics always use native 3D geometry.

- Main baseline page: http://gsv.local:5194/baseline-comparison.html
- Latest neural transfer: http://gsv.local:5194/baseline-comparison.html?maps=card098
- Detailed article: http://gsv.local:5194/explorations-baselines-and-combinations
- Latest sealed interpretation: gsv:/data/latent-basemap/sandbox/overseer-codex/card098-combined-root-interpretation.json

## Next experiment, not yet admitted

The concrete followup is one fresh warmup arm fitting teacher distances on existing encoder-neighbor pairs and broad random pairs, followed by the unchanged graph phase. This avoids claiming that absolute coordinates are the right transfer target, without introducing an unmeasured teacher-kNN construction. It changes more than coordinate-frame invariance and needs its own controls.

Root reviewed the source proposal and deferred launch: the conservative training/projection/fitted/heldout caps alone total 9,900 seconds, exceeding the remaining window before preparation and verification. No shortened dose, relaxed metric scope, extra authority, or filler GPU work is authorized by that proposal. It is preserved for a later admitted study.

This campaign still relies on repeatedly exposed development queries and a small number of training seeds. Query/panel intervals are unadjusted and are not seed-population intervals. Larger baseline fits were inventoried; we did not complete a new, comprehensively matched larger-than-2M native baseline benchmark. The fully audited native baselines in this window are 2M. No universal winner or checkpoint promotion follows.

## Final accounting and preservation

The 101-entry window ledger reconciles to 15,126.488029 seconds (4.201802 hours) of charged GPU-stage occupancy, including setup/controller occupancy and 180 seconds of fully retained conservative root closure charges. This is not compute utilization. CPU fitting, audits, scoring and reporting are separately accounted; no claim that subtracting this from 36 hours measures idle time is made. Failed attempts and the Card098 root-preparation overrun remain preserved. Final evidence: gsv:/data/latent-basemap/sandbox/overseer-codex/research-window-final-closeout-20260915.json.
