# Card085 runner CPU readiness

Status: **CPU preparation complete; device compatibility and measured admission pending root release.** No GPU was used. No Card084, historical control, root protocol or scorer was edited.

Isolated worktree `/data/latent-basemap/sandbox/card085-code`, branch `card085-fresh-uniform-history`, commit `76dfbda`. Runtime manifest SHA256 `26c39cbcaded77a25f9c4ed13630634833028b738da54ae682a01f36fe0860bb`,485 files. Parent is frozen075 (`a54b05f`), not084. Unchanged core/sampler/model/loss files preserve the legacy075 uniform policy; no attraction hook from084.

## Historical compatibility

[CPU evidence](card085-history-compatibility.json):27/27 checks pass. Directly loaded endpoint checkpoints establish023 constantLR.001/400000 successful steps,075 constantLR.0001/60000, scheduler_steps0;400169/60024 attempts,169/24 bounded AMP skips. Both saved AdamW groups have betas(.9,.999),eps1e-8,weight_decay.01,decoupled weight decay, noAMSGrad; clipping1 and deviceFP16 agree. Saved endpoint tensors match their model files; loaded-module hashes agree with the retained source.

023 and075 core files differ only by the default-off054 stateless landmark hook. Sampler, MLP, loss and prefetch bytes agree. Both-on band1/cap4, binary fixed15, half radii, graph identity and075's exact023 starting tensors agree. Proposed fresh stage loads the original2D champion **configuration** before injecting the untrained3D tensors, preserving its initialization/RNG construction; finish loads the same023 configuration as075. Fresh/finish residency budgets10/14GB preserve the respective historical paths; global cap remains30GiB.

The untrained2D tensors were reconstructed from random seed42 after discarding champion weights, then the3D tensors were reconstructed using the original copied first-two rows plus fresh third row. Both reconstructions are tensor-exact. Original3D file SHA `3995f1dd65a6c427b32a2903794c27de365469e40d5381abdfbd1f78f952540b`, named state digest `5544a31160054bcc`.

Actual hashes of all five staged input-manifest files were checked on CPU (2.903s). No new graph, draw or query IDs were produced. Validation count is10660, not10800; scoring and IDs remain root-owned.

**Not yet established:** same-device numerical replay. The new worker compares original023/proposed and original075/proposed in separate processes, on the full2M support, from fresh historical starts for8 successful steps and from genuine historical retained epoch20(023)/epoch2(075) checkpoints for8 more. It compares model, Adam moments/groups, scheduler, scaler, CPU/CUDA/sampler RNG, permutations/cursors/ranks, counters and epoch. Proposed replay invokes the actual085 configure function with the unchanged historical policy, so it tests configuration as well as core bytes. Any inequality stops the chain before training; no replacement ranked control is created. Historical ambient CUDA/driver settings are not newly reconstructed by CPU metadata; replay records compatibility on the release device, not bitwise reproduction of the entire historical run.

## Prepared execution

- `prepare_card085.py fresh` staged the exact untrained tensors at `card085-train/fresh/prepared.pt`; no optimizer state is copied. The finish preparation does not exist yet: it is built only from a validated400K fresh endpoint, copying model tensors only.
- `card085_fit.py`, `card085_common.py`, `card085_resume.py`: full400K/.001 then60K/.0001, constant successful-step budgets; separate optimizer/scaler/sampler reset. Identity includes phase, full dose, actual warm file and parent, original initialization, source manifest, graph/radii, runtime, frozen protocol, sampler/weight settings and corrected validation count. Wrong identities fail with a field-specific message.
- `gpu_card085_graph_canary.py`: actual1536D/2048-width production batch on512-node fixed15 graph, first-successful-step optimizer reset check, genuine mid-epoch and epoch full-state twins for both stages; wrong arm/warm/radius-manifest/dimension/LR/policy/dose/graph/source/init/parent rejection checks assert the exact expected error. These device controls are prepared, not executed.
- `gpu_card085_preflight.py`: production2M500/3500 successful-update fits, real checkpoint serialization reserve and epoch-count extrapolation. Fresh preflight uses the exact fresh head. Initial finish timing is explicitly an untrained-weight cost proxy; the chain reserves another240s and requires a second finish preflight from actual U400 before starting60K. No claim that short timing fits execute a full production epoch; the historical compatibility replay separately exercises real epoch resume. All estimates are admission checks, not permission to shorten dose.
- `run_card085_chain.py`: immutable root release and runtime/input hashes, actual ancestor-owned external flocks inspected without reacquisition, resource monitoring, cumulative journaled reservation/settlement under the shared ledger lock, fresh explicitPASS receipts with mtime>=stage start and runtime/history hashes. These receipt gates cover replay, canary, each preflight and final per-stage validation. Missing/stale/wrong receipts fail closed.

Budgets:10800s inclusive total; fresh9000s and finish1500s cumulative stage allocations; shared replay/canary/controller count against the card total. Initial and actual finish preflight count against finish. Admission reserves actual-finish preflight240s in addition to both full production estimates. Controller120s is reserved and settled; failed subprocess time remains charged. Both actual external locks, globalVRAM<30GiB, process-treeRSS<32GiB, deadline23:50:55Z. No ledgers were created or charged during CPU preparation.

## CPU validation and remaining release gates

[CPU contracts](card085-cpu-contracts.json):35 checks PASS, including missing/stale/nonPASS/wrong-runtime/wrong-history receipts, field-specific wrong identities, real075 full-state schema and corrupted scaler/RNG/cursor/rank rejection, doses, budgets and absent-release refusal. All new Python files compile. Source and prepared-state checks pass; no numerical GPU test has been run.

Root should bind at least the frozen protocol, CPU history receipt, CPU contracts,085 runtime manifest, fresh preparation+prepared tensors, original initialization, historical loaded-source/checkpoint/model inputs and existing input manifests in its immutable release. A machine-readable suggested file binding list accompanies this report in `card085-runner-readiness.json`; it is **not a release**.

Expected launcher after root review/release is the existing external-wrapper pattern:

```
/usr/bin/flock -n /data/latent-basemap/.gpu_lease /usr/bin/flock -n /data/latent-basemap/sandbox/.gpu.lock /home/enjalot/code/latent-basemap/.venv/bin/python /data/latent-basemap/sandbox/card085-code/experiments/sandbox/run_card085_chain.py
```

Root owns unit creation, frozen release, scoring and recovery. The chain needs release fields `PASS:true`, `card:"085"`, `runtime_sha`, `limits` exactly as `card085_budget.LIMITS`, and `files` mapping absolute paths to SHA256. This document grants none of those permissions. CPU compatibility found no mismatch; device mismatch or failed full-dose admission must STOP for root revision.

## Root scorer integration review

Verified all file hashes in `card085-root-scorer-ready.json` and its9 passing gate-only contracts. Root scorer imports the supplied `card085_common`/`validate_arm` interface and uses the matching fresh/finish model and preparation paths. Its poller consumes the chain’s `TRAINED_VALIDATED` status. Fresh maps to023400K; finish maps to075460K, with original023 retention. No scorer changes or fork are needed. Device numerical compatibility and joint measured admission remain pending; CPU integration is not historical GPU matching.
