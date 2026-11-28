# DINO replay beyond the training graph: large stability benefit not demonstrated

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-result.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-independent-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-independent-movement-perq.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-reception-perq.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-result-review.md`.
**Models:** `gsv:/data/latent-basemap/sandbox/dino-arrival-t0/replay-updates/`.
**Plan:** [Cards006/007](../../guides/plan-offgraph-replay-20260910.md).

## Decision

The tested200K-bank/.02-weight recipe did not demonstrate the predeclared large
unseen-stability benefit. OUT replay (old real images absent from the training
graph) has a lower confirmation p99 point estimate than equally expensive IN
replay (old active-training anchors), but the paired interval includes zero and
the reduction is far below the required halving. Both fail the absolute deployment
p99 limit. Smaller effects remain unresolved; this is not proof that replay in
general cannot improve generalization. Jina card007 continues unchanged.

Primary confirmation and quality results independently reviewed. A secondary
old-seal cohort bug and remaining reporting omissions were sent to runner for
one consolidated CPU correction, including fixes before Jina scoring. No new
GPU arm, stop or parameter change is warranted by the reporting corrections.

## Controlled setup

Both arms start independently from the original real-only DINO2M T0 head and
update on the same2.4M graph (2M real +400K synthetic). Existing anchor loss.02
is retained. Each adds preservation loss.02 on819 examples per step from a fixed
200K bank, balanced40K across five old real source labels. IN uses active old
training anchors; OUT excludes both training draws and the entire old evaluation
seal. The fresh confirmation sample has10K examples,2K/source, excluded from
both banks, both training draws and the old seal. ID/exclusion audit passed.

Actual updates use device_fp16, batch16384, seed42, no grouped/reuse environment.
Both reached140000 successful positive-LR optimizer updates at constant.0001 LR
in the truncated plateau schedule. Attempted batches were140067(IN),140064(OUT),
with67/64AMP skips. Earlier descriptions calling these exactly140K attempted
batches were inaccurate. Same sampling rules/seeds do not imply literally identical
sampled edge streams after different skipped batches/model-dependent rank refresh.
Warm-start hash3797fe9819dcd808 matches both arms and original T0.

## Movement on new confirmation queries

All movement is divided by fixed original T0 centroid-p90 radius33.6717 after
rotation/translation fitted only on original active anchors, without rescaling.
Independent audit projects exact stored FP16 inputs through the student, matching
cached teacher inputs. Raw unaligned values, per-point IDs/groups, R/t and paired
aligned arrays are saved in the independent audit receipts.

| Confirmation measure | IN replay | OUT replay |
| --- | ---: | ---: |
| Mean movement | .007922 | .007514 |
| p95 movement | .014235 | .016339 |
| p99 movement | .187743 | .161912 |
| Count above .05 radius |268/10000|263/10000|
| Count above .10 radius |161/10000|165/10000|

OUT p99 is approximately13.8% lower, but fails the halving requirement
(IN/2≈.09387). Paired query bootstrap95% interval for p99OUT−p99IN is
[-.05174,+.01014]. Coverage hypothesis gateFAIL; deployment p99<=.05 alsoFAIL
for both. The mean passes. Other tail statistics do not uniformly favor OUT.
Posthoc overlap at>.05:170 shared failures,98IN-only,93OUT-only; this identifies
cases to inspect, not a proven geometry/encoder mechanism.

Own-bank p99 from the runner is.004843(IN) and.007620(OUT), and graph anchor-holdout
p99.007933/.007665. Thus fitted/replayed rows remain much steadier than wholly
unseen rows. Different own banks are different point sets; compare the shared
confirmation set for the causal claim. Single seed/update; bootstrap quantifies
query uncertainty rather than repeated-training variability.

## Quality retained, with modest arrival improvement

| Measure | IN | OUT |
| --- | ---: | ---: |
| Synthetic B250 recall |.774204|.770648|
| B250 gain over frozen |+.008222|+.004667|
| B250 difference from original anchored |−.000389|−.003944|
| Synthetic B2000 recall |.886259|.882611|
| B2000 difference from original anchored |+.000296|−.003352|
| Worst old-source B2000 loss vs frozen |.003000|.006222|

Unrounded audit confirms both old-quality gates pass at both budgets, and both
arrival-retention differences are within.005 of original anchored. Runner paired
B250 gain intervals are positive (IN[.00515,.01131], OUT[.00157,.00782]). This does
not retroactively pass card005's original.03 minimum synthetic-gain gate. OUT
also has slightly lower B2000 recall than frozen (−.000519), so do not claim
positive arrival gains on every measure.

## Secondary scoring corrections

The initial movement scorer labeled all10660 seal queries' aggregate as old,
including arriving synthetic and diagnostic queries. Correct old-real-only6000
query audit gives INmean.007198/p99.175844, OUTmean.007159/p99.173129;
>.05 counts143vs171. The independent confirmation sample—and therefore primary
verdict—is unaffected by the label/filter error. Require the corresponding Chinese
exclusion in Jina's old-query aggregate. Teacher/student re-normalization mismatch
has maximum pointwise effect below.0001radius here; matched-input audit preserves
primary verdict. Gate rounding, missing-control handling and per-point persistence
are being corrected in shared scorers. Cross-group/natural-weight/control diagnostics
remain pending in the runner's consolidated report; do not imply they are complete.

## Cost and next decision

Occupied arm time2525+2528=5053s≈1.404GPUh; fit time2515.6+2517.7=5033.3s≈1.398h.
Earlier aborted attempt/preflight is separate and charged in batch ledger. Both
arms are under1.1h cap; exact-step snapshots and epoch resume files were validated.
Jina is still executing the analogous authorized experiment. Wait for its result
before choosing another training intervention. Existing snapshots permit CPU dose
and example inspection; no best-checkpoint claim should be selected on this seal.


## Final reporting closeout

Codex completed the corrected movement/reception scorers, controls on confirmation,
raw/per-point movement with IDs, cross-group hit/denominator arrays, natural weights
and unrounded fail-closed gates. Original DINO receipts are preserved. Final
report: `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-result.md`. Original anchored alone confirmation
p99 is.154057 versus OUT.161912; differenceCI[-.013298,+.045033] includes zero.
Primary OUT-versus-IN failure and both deployment failures remain unchanged.
Jina also completed; see the Jina replay result log for the separate quality tradeoff.
