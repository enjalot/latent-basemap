# Required neighborhood continuation — selection and admission forecast

November 07, 2026, 11:59:51 AM EST.

The complete18-fit ladder selects **P16_U16** by the registered common teacher-normalized B15 rule: score0.101870094, versus0.100050589 for P16_U4. This is one common width1118 /524,288-update starting configuration, separately fitted on each source. It is not a claim that this cell is best at every reference tier or metric. The selected models and all scores are bound in04-selected-pair-round.json. All18 model/projection/rank checks and both baseline reproduction/input authentication checks passed; no task failures so far.

Reason for the next fits: the ladder improves some unseen detail, especially MONET, while the dense-teacher gap remains large. The required explicit neighbor-pair comparison now tests whether relative local supervision adds true B15 and teacher retention beyond equally long coordinate continuation. This is a different objective on the selected model, not an unchanged filler fit. No reconstruction diagnostic was used to choose the starting cell, coefficient or horizon.

Run the exact pair-v1.md recipe: MSE_CONT and PAIR_CONT from the bound selected checkpoint,131,072 additional updates each, fresh Adam, cosine0.0001→0.00001, all original anchors and targets. Pair supervision uses only registered A-only teacher pairs/negatives. Before either continuation, perform the frozen32-fine-batch A-only gradient calibration on each source; bind both finite lambda outputs and report clipping/achieved ratios. No coefficient choice uses query outcomes.

Measured comparable P16_U4 optimizer-loop cost is541.404seconds at131,072updates. Expected per-source MSE stage=549.404s, pair stage=1365.510s (2.5× loop plus loading); conservative upper allowances=664.685/1919.914s (pair3.5×). These are forecasts, not measured pair costs. Extra endpoint work means the arms are update/anchor matched, not FLOP matched. The next round expects1.064 fitting hours; its upper GPU-stage allowance including600s consumers is1.603h. With paid work, projected required total upper=4.159h/8h. Additional numerical CPU planning allowance8core-h remains below40h. Actual first pair cost will update the forecast.

Useful fitting so far is2.395385h. The5–7h fitting target therefore requires adaptive work after this required round unless a written forecast meets the user’s early-stop condition. The next adaptive fit is deliberately undecided until both sources of this matched round are evaluated; its reason and measured forecast will precede launch.

Primary claims remain PAIR_CONT−MSE_CONT and each continuation−selected start, all four fine/global/development cells, all six budgets. Joint success requires positive paired lower bounds for both B15 and teacher retention in all four cells. Other panels/levels/views remain saved; selection is exposed and intervals conditional. Sealed rows, confirmation sets and predecessor reserves remain closed.

## Pre-launch clarification A1

The600-second remaining consumer allowance already includes both60-second calibration allowances (120seconds total). The other480seconds covers projection, standalone serving, original-conditioning readout and measurement contingency for the four new models. Calibration is not an additional allowance and does not count toward fitting hours. Both sources’ finite gradient norms/lambdas and selected-model, graph and event bindings will be persisted before either continuation starts. Undefined achieved gradient ratios from A1 remain explicitly reportable. No numerical forecast, model selection, horizon or loss recipe changes.
