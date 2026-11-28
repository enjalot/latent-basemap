# What survives before the final activation?

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card059-scoring/`; [protocol, producer, independent audit and paired scores](2026-09-13_card059-collapse-decomposition/).

Card059 is an exploratory CPU decomposition on Card057's exposed 512-query panels and 250K reference. It has no promotion gate. Every alternative preserves active FP32 coordinates and only changes the exact collapsed pile. The repair supplies an offset vector with a magnitude and a direction. We separated these components before looking at the alternatives' scores.

| Construction | Ordinary 2M B15 | Half-strength 4M B15 |
|---|---:|---:|
| Original pile | .10490 | .15857 |
| Original repair | .24544 | .26589 |
| Original norm, shuffled empirical direction | .23932 | .26497 |
| Original norm, one reference-derived ray | .23893 | .26432 |
| Shuffled norm, original direction | .11302 | .16250 |
| Independently shuffled norm and direction | .10534 | .16107 |
| Original norm, isotropic random direction | .08203 | .13294 |
| Constant reference-median norm, original direction | **.33919** | **.34010** |
| Constant reference-median norm, isotropic direction | .10885 | .15560 |

The original norm orders useful neighbors along even one fixed ray. But this is not the only surviving information: equalizing magnitudes exposes a stronger directional ordering, improving B15 over the original repair by .09375 [paired descriptive 95% CI .07891, .10885] and .07422 [.06055, .08828]. Random directions at the same constant radius do not reproduce that improvement. Arbitrary jitter is therefore not an adequate explanation for these observed controls. Magnitude and direction interact; shuffling magnitudes overwhelms the finer directional distinctions, while equalizing them can reveal those distinctions.

This supports a targeted follow-up using normalized directions and a fixed radius. It does not establish a deployable repair: controls were compared on exposed queries, constant radius was computed from the existing reference, latency and general-panel quality for this alternative have not been tested, and only one random draw was used per randomized construction. Confidence intervals condition on that draw and the fixed head/reference. The single-ray control is deliberately one-dimensional and may itself look like a band. No claim about removal of visible bands or their corpus prevalence follows.

All constructions retain the original B250 and B2000 on these queries. Card059 took 41.72 CPU seconds with no GPU. The producer passed 300 checks; a separate 274-check audit independently reconstructed all six perturbations in extended precision, checked actual FP32 outputs and active bytes, and recomputed tie-aware retrieval at four additional fixed queries per head and alternative. Full persisted coordinates remain at the machine-prefixed asset path; compact paired scores, source files and content hashes travel with this note.
