# Replay launch review: canaries pass; first attempt stopped for execution guards

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/cards006-007-gpu-canary.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/cards006-007-launch-review.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/cards006-007-attempt1-stop.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/cards006-007-independent-bank-audit.json`.

## Scientific readiness

Strengthened CPU canaries at768/1536 pass loaded-row/target pairing, nonzero
student gradient and frozen-teacher checks, disabled-path equivalence and malformed
bank rejection. Tiny64D DEVICE canary passes real loader/global RNG equality,
replay-enabled resumed model endpoint equality, retained/loadable inference snapshots
and mismatched bank/weight/mode rejection. Scope is that tiny canary, not a claim
that every production configuration has been exhaustively tested. The test caught
and fixed a replay-bank identity hash omitting input features (now IDs+X+targets).

Independent CPU audit verifies unique200K IN and200K OUT banks per domain,
IN active-anchor membership, no sealed reference/query overlaps, and OUT/confirmation
exclusion from both training draws. DINO confirmation10K and Jina20K are disjoint
from both banks and all training/evaluation IDs. No model scoring was repeated.

## Actual launch and corrective stop

Sequential chain began12:35:57UTC, first DINO IN arm only. It was healthy at
96%GPU utilization and approximately18.4GiB resident GPU memory. The four arms
were queued sequentially; they were not four simultaneous training processes.
Preflight extrapolations were DINO .841h and Jina .702h per arm, approximately3.1h
for all four fits, excluding separately counted preparation/other occupancy.

Codex found concrete differences between the promised execution guards and the
running shell script: no1.1h per-arm timeout; chain service6h limit instead of
5.5h including preparation; checkpoint interval10epochs with37641 batches/epoch,
so no resumable checkpoint before the140K endpoint; validator accepting>=130K.
At12:40:02.875UTC Codex stopped the exact chain invocation
97c652654f974d5b8844c7dac50b49aa (MainPID1097506), approximately246seconds spent.
No completed arm/result is used. Preserve attempt logs and charge occupancy.
Runner acknowledged the review and began authorized repairs/restart preparation.

Required repairs: epoch1 resume checkpoints, exact140K completion/all three
inference snapshots, full training counters/actual pipeline, per-arm and total
budget enforcement including abandoned attempts, immutable admission identity,
and current readiness metadata. No scientific parameter, bank, graph or threshold
change. Same5.5h batch/cumulative14h/window deadline. Restart needs no owner approval.

## Actual DINO update residency

Live replay usedauto→device_fp16, despite the readiness prose sayingdevice_int8.
Original card005 UPDATE logs independently showdevice_fp16 at09:14:58 and09:55:13;
the fresh-final training at07:53:56 useddevice_int8. ParametricUMAP.load does not
restore savedx_residency. Preserve matching update behavior and correct metadata;
do not change the replay recipe to follow an inaccurate label. This finding does
not invalidate the IN/OUT comparison or justify another baseline training run.

## Coordination repair

Both Claude sessions displayed dim suggested prompts without a trailing ANSI reset;
the safe sender incorrectly treated these as drafts. Extended only the dim-span
end condition to accept end-of-line, retaining cursor-position and busy checks.
Five small cases verify dim suggestions accepted and plain/mixed typed text rejected.
No real draft overwritten; Codex composer remains native-queue-only. Runner and
watcher received the execution-repair instructions; no ACK event loop was created.


## Attempt2 restart accepted — 12:48UTC

Restart12:46:30UTC verified against live unit/process tree. Actual per-arm
3960s timeout, service5h21m plus540s charged preparation/abandoned attempt,
epoch1 resume checkpoint interval, exact140K validator and admission identity
are in place. Runner now records full training counters and observed pipeline.
Only DINO IN is training, GPU96% and~18.4GiB; other arms are sequentially queued.
No additional stop/restart warranted. First snapshot/checkpoint will be verified
when execution reaches35K/~37.6K; no completed scientific result yet.

Receipt: `gsv:/data/latent-basemap/sandbox/overseer-codex/cards006-007-restart-review.md`.
Cost ledger still includes approximate historical/short-canary time; distinguish
it from exact measured occupancy at closeout. Conservative8.2h prior + .15h prep
+ four1.1h stage caps remains below14h. Large graph/substrate admission identifiers
use size+mtime rather than content hashes; head/anchor/replay hashes are recorded.
