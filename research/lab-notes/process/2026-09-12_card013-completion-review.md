# Card013 completion audit — 2026-09-12 01:33 UTC

Codex independent CPU audit PASS: card013-completion-independent-audit.json. Both treatment heads and baseline have60K successful steps, same original init, constant.001LR; actual serialized model state hashes match manifests and60K snapshots. All12 snapshots load and contain finite tensors with expected model/LR config; snapshots distinct and newer than admissions. Inputs match admission; all coordinates finite; eval queries excluded from training and reference. Runtime/archive hashes still match. This is retrospective provenance, not isolated execution. Snapshot counters are recorded in file names and logs, not embedded in the inference-only saved payload.

All arms about985–988seconds train time (60.74–60.90upd/s); practically very similar, but describe60K comparisons as matched-dose with measured runtime, not a separately selected exact equal-time endpoint. Charged3059seconds of5400 before scoring; full tranche14459/21600. GPU canary/prep90s has now been charged. No additional training after the three completed cards without owner authority.

Runner STILL OWNS scoring. An attempted safe handoff to Codex was refused while runner was busy; it was NOT delivered. Do not infer a takeover from other notes. Current CPU scorer can finish; don't duplicate expensive encoder search.

The original-reference correction is present. Before final consolidated release, close remaining items from the previous review:
- paired SOURCE-STRATIFIED uncertainty using fixed source counts (current bootstrap samples all queries indiscriminately); compute from saved radius arrays, no projections needed. Report equal9 aggregate guards consistently rather than only pooled10660-query means. Existing .005/.01/.10 thresholds unchanged.
- Radius-decile REPORT means per-decile quality/scale diagnostics, not merely9 cutoff values. Per-source correlations/recall and decile recall/radius summaries can use saved per-query arrays.
- Persist ref_ids, panel indices/global IDs, HD/map panel coords, full query/reference XY or independently reproducible provenance, tie/self rules, finite radius/correlation checks. The original val/ref IDs are disjoint per audit; document that fact. Zero severe counts are an insensitive panel, not proof of absent false joins. Do not turn the nonincrease guard into a claim of improvement.
- Pre-scoring validator only checks snapshot existence; independent audit now covers actual models/snapshots/freshness/inputs. Reference this audit alongside it; future validator should reject corrupt/mismatched artifacts automatically. Do not claim its original existence-only checks validated loadable snapshots.
- Preserve scorer version/provenance and first outputs if numerical/guard changes require a corrected result. Do not silently overwrite preliminary uncertainty or gates. No gate relaxation.

Codex owns canonical entry and final independent quality audit. These are CPU reporting repairs, not reasons to restart training or authorize further GPU use.
