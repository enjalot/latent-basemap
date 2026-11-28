# Native recursive state: final schedule flag comparison

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-native-policy-preparation/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-native-policy-score-attempt1/`; http://gsv.local:5194/baseline-comparison.html?maps=policy

Two fresh modern Adam endpoints restore the same complete native recursive final-entry state, including directed graph, coordinates, RNG payloads, aliases and every other argument. Only `good_initialization` changes. Both run 200 epochs: false has 100 warmup epochs and initial alpha2.0; true has25 and0.5. This follows the earlier recursive-coordinate transfer study but does not use its endpoint as the paired control.

| Metric | False | True | True-minus-false paired95% interval |
| --- | ---: | ---: | --- |
| Recall B250 | 66.3259% | 66.1111% | −0.2148pp [−0.9115,+0.4741] |
| Recall B2000 | 86.2519% | 85.7037% | −0.5481pp [−1.0000,−0.1333] |
| Panel AUC | 0.271959 | 0.271170 | −0.000789 [−0.002649,+0.001147] |
| Scale-fitted stress | 0.405073 | 0.393910 | −0.0111635 [−0.0121257,−0.0102056] |
| Native-radius Spearman | 0.571948 | 0.569232 | −0.002716 [−0.024133,+0.018877] |

True improves stress but reduces B2000 recall and panel QNX. B250, AUC, radius and direct-distance-ratio intervals cross zero. No overall winner, B250 gain, equivalence, seed-population or full-recipe claim. One realized recursive state; modern replay controls are distinct from initialization repeatability.

Population: fitted2M DINO/native3D,900 queries excluded from1,999,100 references,1,800-point panel, five source strata. All13 registered metric fields/19 scalar components retained. Paired2,000-draw source-stratified query or panel-point intervals are unadjusted exposed-development evidence. Both maps have2M unique coordinates.

The independent numerical audit passed61,181 new checks and zero inherited checks. Root checked63 terminal/coverage/claim conditions. Scoring pilot, producer, independent audit and root closure settled500.563997s within1800; study terminal spent849.850357s before later CPU display work. Separate bounded display/browser work settled5.691125s in the root bucket;37 browser controls verify exact displayed estimates/intervals, original baseline presets, both full2M maps, Procrustes, flat planes, same-ID flashlight and mobile sizing. No GPU work in this study.

Preserved incident: the original capture root reviewer expected obsolete nested graph-field names. Native capture passed; an isolated root-only review correction consumed the same sealed capture without rerunning it. All original source, failed receipt and cost remain. A later watcher pause used an evidence list where the actual helper requires a single path; the pause metadata was corrected without editing runtime or watcher classification.

Root interpretation: `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-native-policy-fitted-root-interpretation.json`.
Root terminal: `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-native-policy-score-attempt1-root-terminal.json`.
Visual checks: `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-native-policy-visual-review/browser-controls.json`.

Next: prospectively examine replication of the larger random-versus-recursive initialization interaction across fresh seeds43/44 and all three engines. This is source preparation, not an execution allocation. Keep current final schedule policies fixed to isolate initialization repeatability.
