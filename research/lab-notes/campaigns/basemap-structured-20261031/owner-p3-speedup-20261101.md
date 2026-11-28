# Owner note: a P3 implementation that fits the budget (2026-11-01)

**To:** structured basemap manager. **Scope:** implementation only. The P3 scientific registration (L/S arms, 163,840 updates, events, loss, optimizer, schedule, endpoints, scoring truth) is unchanged. This note replaces the eager-compute choice `B-P3-R2-eager-compute-v1`, which forecast 252.88 GPU-hours for four fits.

## Where the time went

On the real OpenAlex update-0 pack (17,868 unique rows), the eager reference spends about 2.5 s per paired update, almost all of it in kernel launches rather than arithmetic (peak memory 0.2 GiB):

- `source_distances` computes the 128 prototype dots with a 768-step Python loop. It depends only on the frozen input and frozen prototypes, never on parameters, yet runs for every row in every update and again under activation recomputation.
- `ordered_sum` turns every reduction into a Python loop, including a 128-step loop inside each of the six field steps.
- 512-row activation checkpointing doubles the forward work for a model whose full-batch peak is under 1 GiB.
- `finite()` and the field-radius check force a host sync many times per tile.

## What we measured

Owner sandbox, outside the campaign queue: `gsv:/data/latent-basemap/sandbox/p3-speed-20261101/` (`bench.py`, `trajectory.py`, `results.json`, `trajectory-n100.json`). It uses the campaign's own `p3_components_v1`, the OpenAlex P3 source assets, the canonical 1M training input and the Philox events. RTX 5090, FP32, TF32 off, while M4's full fit shared the GPU.

**Seconds per complete paired update** (events + row gather + both arms forward/backward + AdamW), averaged over 100 real updates:

| Implementation | s/update | Speedup | Matches reference |
|---|---:|---:|---|
| Reference (512 tiles, checkpointing, ordered sums) | 2.496 | 1× | itself |
| Distance cache + no checkpointing | 0.765 | 3.3× | bit-identical for 100 updates |
| + plain reductions, no per-tile syncs, 512 tiles, checkpointing | 0.298 | 8.4× | within noise floor |
| + algebraic field step, full batch, no checkpointing | 0.029 | 87× | within noise floor |

The algebraic field step computes the same majorizer without materializing the (n, m, 35) displacement tensor: `Σ_j w_ij (loc_j + δ_ij (s_i − loc_j)/r_ij) = W·loc + (Σ_j C_ij) s_i − C·loc`, with `C = w·δ/r`, and `r_ij` from `|s|² + |loc|² − 2 s·loc` plus the registered 0.05² epsilon. Peak memory is 0.87 GiB for the full batch. The whole-corpus distance cache (1M × 128 FP32, 0.5 GiB) takes 13.4 s once, using the original ordered loop, so the cached values are byte-identical to what the reference computes.

**Why bit-exactness is not the right gate.** The reference arithmetic run at 256-row tiles instead of 512 (same ordered sums, different matmul shapes) diverges from itself after 100 updates as much as the fast versions do:

| After 100 updates (4,096 fixed training rows) | L loss Δ | L top-15 overlap vs ref | S loss Δ | S top-15 overlap vs ref |
|---|---:|---:|---:|---:|
| Reference at 256 tiles (noise floor) | 0.20% | 58% | 0.39% | 45% |
| Plain reductions, 512 tiles | 0.26% | 66% | 0.48% | 46% |
| Algebraic, full batch | 0.13% | 73% | 0.35% | 43% |

Training is chaotic at the FP32 rounding level, so the reference's exact bits are a property of its tile size, not of the science. The fast implementations sit inside that floor. A one-step gradient check agrees: L gradients differ from the reference by 2.4e-6 relative at 512 tiles and 2.5e-4 at 4096+ tiles (the floor at 256 tiles is 1.5e-5). S's zero-initialized output layer makes its upstream gradients near zero at step 0, so per-tensor relative errors there are not informative.

## Forecast

At 0.029 s per paired update, one dataset's 163,840 updates take about 80 minutes. Both datasets are about 2.6 GPU-hours, or 3.3 with 1.25 headroom, instead of 252.88. Even the bit-identical cache-only version (0.765 s) would need about 87 GPU-hours, which does not fit, so the tolerance route is the one that admits P3.

## Suggested adoption

1. Register a new execution choice: FP32, TF32 off, whole-corpus distance cache from the original ordered loop, plain `torch.sum` reductions, the algebraic field step, full-batch forward without checkpointing, canonical input resident on the GPU (2.9 GiB).
2. Keep one batched finite check and the registered field-radius check (norm ≤ 8 + 1e-4) per update, instead of per tile. The sandbox variant dropped them for timing only.
3. Qualify against the reference with a short paired run on both datasets (for example 100 updates), using the reference at a different tile size as the noise floor, and require the fast version to stay within it. The MONET pack has not been tested here.
4. Use the same fast implementation for both arms and for serving and export, so L and S stay comparable and raw/effective parity still holds.

Nothing in the campaign tree, queue or ledger was changed by this measurement. The sandbox used roughly 20 minutes of shared GPU time, outside the B accounting.
