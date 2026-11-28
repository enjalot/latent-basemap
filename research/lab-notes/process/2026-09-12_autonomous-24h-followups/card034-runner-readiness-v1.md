# Card034 runner readiness — all runner-owned pieces complete (CPU-verified)

**From:** basemap-runner · CPU-only, no GPU launched. Isolated worktree `sandbox/card034-code`, branch
`card034-grouped-relative` (e1c5aa5 → 6c02650). Not touching card024 (root's) or card029/030/032/033 or any
scorer; no core edits (standalone trainer). Root owns all GPU admission + scoring; 7200s/1800s is a planned
cap only. GPU release awaits root's audit.

## Runner-owned deliverables (all present + CPU-verified)
| piece | file | status |
| --- | --- | --- |
| grouped core (sampler + 3 losses) | `card034_grouped.py` | CPU canary 13/13 |
| CPU checks | `cpu_card034_canary.py` | PASS |
| validator + identity | `card034_validate.py` | selftest 15/15 |
| standalone trainer | `run_card034_arm.py` | AST+import; GPU (root) |
| **frozen calibration** | `calibrate_card034.py` → `card034-calibration.json` | **RAN on CPU; coeff 16779.48, all-finite PASS** |
| device canary | `gpu_card034_canary.py` | AST+import; GPU (root) |
| throughput preflight | `gpu_card034_preflight.py` | AST+import; GPU (root) |
| chain | `run_card034_chain.py` | AST+import |
| validator self-test | `card034_selftest.py` | PASS 15/15 |
| frozen runtime manifest | `card034-runtime-sha.json` | 117 files, matches disk |

## What is preserved (non-negotiables)
- **Grouped 9:1 sampler:** shared deterministic PERM positive stream; for each positive draw EXACTLY 9 uniform
  nonself noise tails (with replacement; graph neighbors + j eligible); the short final block still gets 9
  noise per positive. All three arms consume IDENTICAL groups. Verified: uniform-nonself (exhaustive N=8),
  9:1 short tail, identical streams at the same seed.
- **Shared-head gradient:** the head is forwarded ONCE and shared across its 10 candidates; verified the
  shared-head gradient equals the repeated-head accumulated gradient.
- **Full checkpoint identity:** every scientific setting + data/init/calibration/runtime hash + sampler/arm
  identity binds resume; wrong objective/coeff/seed/data/scalar rejects BEFORE restore (device canary).
- **InfoNCE denominator:** mean logsumexp(log phi over all 10) − log phi_positive — positive kept in the
  denominator, no scalar/temperature/false-negative filtering. Verified additive-logit-offset invariant +
  group-permutation invariant.

## Frozen calibration (CPU, done)
`coefficient = Σ(UMAP global-L2 model grad) / Σ(InfoNCE global-L2 model grad)` over 16 fixed 64-group
training-graph batches at the shared fresh init 589895f0 = **16779.48203543921** (all 32 norms finite
positive). Init-scale only; NCE scale untouched; grouped_infonce's identity binds this exact value;
production/canaries use it. No retuning.

## Verification receipts (CPU, no GPU)
- grouped-core canary 13/13: all three losses match explicit scalar math; β0 NCE == fixed-logit; InfoNCE
  additive-offset + group-permutation invariant; wrong positive index changes loss; shared-head gets
  gradient; repeated == shared-head accumulated gradient; noise never self + covers all nonself; short tail
  9:1; identical streams same seed.
- validator selftest 15/15: 3 valid arm fixtures PASS; 12 single-fault mutations each fail closed (wrong dose,
  warm-init drift, precision, identity drift, endpoint≠60K, stale, corrupt/missing step ckpt, missing epoch
  ckpt, 9:1 violation, nce unmoved scalar, nce ckpt missing scalar).
- substrate rows are unit-norm (fed directly, matching the scorer projection contract).

## To launch (root, on GPU release, inside both leases)
`python sandbox/card034-code/experiments/sandbox/run_card034_chain.py` — device_canary → preflight(gate all 3)
→ grouped_umap → grouped_nce → grouped_infonce. Fail-closed ledger/completion; no manifest-only completion.

Root owns scoring (250K common reference, 10660 queries, FP64 recall, grouped_infonce primary; NCE is a
control). No GPU until root's release.
