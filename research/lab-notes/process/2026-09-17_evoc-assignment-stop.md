# Assignment to an EVoC hierarchy with structural STOP targets

**Machine:** GSV  
**Time:** September 17, 2026, late evening EDT.  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/evoc-assignment-code/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/evoc-assignment-audit-code/root-terminal-review.json`.

The fixed historical native k15 EVoC teacher has six layers and 936 canonical nodes, including the root. Terminal targets include root residuals, internal residuals and leaf groups. A child-or-STOP representation handles skipped layers and variable arity without forcing a residual point into a leaf. The codec reproduced all 600,000 original row/layer labels, checked all 100,000 targets against an independent source-label oracle, and round-tripped all 936 possible terminal nodes. Seven codec controls and two actual Torch CPU loss/model controls passed.

A prospective permutation with seed98610 fixes 80K training, 10K calibration and 10K test rows. All 679 nonempty residual classes occur in training; 257 zero-residual nodes remain possible model outputs. The teacher saw the entire100K before this split. This is exposed transductive teacher imitation, not unseen-population generalization or semantic quality.

Four models use a512→256→128 ReLU trunk, AdamWlr.001/decay.0001, batch1024,200epochs and modelseeds41/42. Flat models have284,968parameters and936outputs. Parent models have339,922parameters and1,362outputs across427heads; each head has child slots plus STOP. The original parent objective averages CE across a row's actual path, then averages rows. Greedy child-or-STOP decoding is used. Structural STOP is not calibrated confidence abstention. Parameter counts and objective weighting differ, so this is a complete-recipe comparison.

| Assignment | Exact terminal agreement | Macro recall | Root residual agreement | Internal residual agreement | Leaf agreement |
| --- | --- | --- | --- | --- | --- |
| Training majority |21.15%|0.15%|100.00%|0.00%|0.00%|
| Training residual centroids |39.44%|72.36%|1.65%|20.04%|84.57%|
| Flat seed41 |54.56%|52.35%|64.73%|42.19%|63.26%|
| Flat seed42 |53.53%|51.55%|58.20%|42.91%|63.37%|
| Parent seed41 |52.96%|49.51%|57.64%|44.22%|60.57%|
| Parent seed42 |53.01%|48.66%|63.40%|42.31%|59.60%|

Test denominators are2,115root-residual,4,276internal-residual and3,609leaf rows; macro recall includes660test-present terminal classes. Parent superiority from the centroid-teacher screen did not recur here. The simple centroid control is much better on leaf groups but struggles with STOP populations; neural models trade leaf agreement for STOP agreement. No best-seed selection or overall promotion.

All four full-dose GPU stages passed actual per-arm timing gates and CPU/device forward/loss checks; their combined outer stage wall was63.634353s. CPU target preparation and independent saved-output audit cost1.047825s and2.562792s. The auditor recomputed64saved-logit rows per split/model from saved weights on CPU, independently decoded parent paths, verified exact IDs and every saved output seal. Root review passed825receipt/count/macro/layer/cohort checks. These are stage wall times, not sustained GPU utilization.

Published as site commit `61afbb04120cf8b8577bc27637220090e9a0e921`: [comparison](http://gsv.local:5194/baseline-comparison.html#evoc-assignment-followup), [article](http://gsv.local:5194/explorations-baselines-and-combinations), [audit](http://gsv.local:5194/baseline-comparison-data/evoc-assignment-audit.json). Browser paragraph/table checks and served hashes pass.

A separately frozen follow-up changes only mean-path CE to summed-path CE, the negative log of the product of conditional probabilities along a terminal path. Same heads, seed pairs, sampler, dose and optimizer; gradient magnitude also changes, so it is a loss-recipe contrast. A four-terminal scalar probability/gradient control passed. Follow-up source and preregistration: `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/evoc-assignment-joint-code/`. Actual results must be audited separately before interpretation.


## Summed-path loss follow-up

Both full200epoch paired arms completed. Exact terminal agreement is52.13/52.53%, versus52.96/53.01% for the original mean-path objective. Macro recall rises to51.35/50.07%; leaf agreement rises to62.68/61.46%, while root/internal STOP agreement falls in both pairs. The loss change shifts the leaf/STOP tradeoff without closing the flat-model gap. Greedy decoding is unchanged; global joint-terminal MAP decoding remains a separate saved-output question.

New stage costs:37.328686GPU seconds and2.065323CPU audit seconds. The original1.047825CPU target preparation is inherited, not newly spent. Independent CPU saved-weight/logit/ID/route checks and569rootchecks pass. Published in `ec43ce0dea6315566d21b28bd1b5a539ee381372`, [paired-loss audit](http://gsv.local:5194/baseline-comparison-data/evoc-assignment-joint-audit.json). Full E0, quantized paths, unseen-population and semantic confirmation remain open.
