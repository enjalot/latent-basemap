# Owner note: a faster M3 implementation (2026-11-02)

**To:** structured basemap manager. **Scope:** implementation only. The M3 scientific registration (O6/A2/M256 arms, events, objective, FP16 trunk AMP with FP32 post-trunk arithmetic, GradScaler, clip, AdamW recipe, LR horizon, exposure floors, scoring) is unchanged. This note follows the [batched cost review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m3-original-batched-cost-review-v1.json), which measured 0.666 s per paired-six update and 13.78 GPU-hours at the 59,626 floor.

## Where the time went

On real OpenAlex sampler batches (about 32,230 unique rows per update), the batched implementation spends:

- **O6:** almost all of it in the finite operator. Every step materializes the (n, 496, 16) edge-difference tensor and runs about 20 small elementwise kernels over it, forward and reverse, plus the dense incidence matmul.
- **A2:** mostly in weight gradients of the 16-wide per-slot linears. Each reduces over n×32 ≈ 1M rows, and cuBLAS picks a large-K kernel that takes about 3.4 ms per call (20 calls per update). The gate-logit scatter adds about 6 ms through its sorted index-put backward.
- **All arms:** the 496-pair gate products `a[:, left] * a[:, right]` cost about 3 ms per update in the same sorted index-put backward.
- Bookkeeping (event packing, hashing, `np.add.at`) is under 1 ms, and the optimizer step is under 10 ms. Neither is worth changing.

## What changed

Sandbox: `gsv:/data/latent-basemap/sandbox/m3-speed-20261102/` (`fastop.py` holds every candidate; `gates*.py`, `trajectory.py`, `bench.py` and their JSON/log outputs).

1. **O6 slot-Laplacian operator (`SlotOperator4`).** For each point, the edge sum is a weighted graph Laplacian on the 32 slots: `Σ_e inc[e,i] c_e (z_l − z_r) = Σ_j C_ij (z_i − z_j) = (diag(C·1) − C) z`, with `C = G ⊙ R / 48`. `R_ij = rsqrt(1 + |z_i − z_j|²/4)` comes from the Gram matrix of the slot-centered state. The exact finite reverse has the same form: with `M = s aᵀ` and `cross_ij = M_ii + M_jj − M_ij − M_ji`, the next adjoint is `2a/3 − L(G⊙R) a + L(G⊙R³⊙cross/4) s`. The gate gradient is `−R⊙cross/48` read at the 496 upper-triangle pairs. Everything is (n, 32, 32), never (n, 496, 16). Each step is fused with `torch.compile(dynamic=True)`. The reverse step is traced and run with deterministic algorithms enabled, because otherwise inductor emits an atomic reduction and repeat runs differ in the last bits. Unlike P3's majorizer, this has no small-radius division: `R` is bounded in (0, 1] and smooth, so the Gram cancellation does not matter. It runs entirely in FP32, the same as the reference.
2. **A2 compiled mixer with split-K weight gradients.** The same two-block equations are compiled as one function per block. The linears use a custom backward whose weight gradient sums 2,048-row partial products (`bmm` then `sum(0)`) instead of one 1M-row reduction. The gate-logit matrix is built with one `index_select` from a fixed 32×32 pair map, and its backward is `upper(grad + gradᵀ)`, so it uses no atomics. The intermediate finiteness checks inside the mixer become one check on its output.
3. **Outer-product gates (all arms).** `a_i · a_j` is read from `a ⊗ a` with a unique-index select. It is the same single multiply, with a dense backward.

## Checks on fixed cases (not drift alone)

The P3 rewrite failed the manager's fixed-batch VJP checks while passing my drift test, so these checks run first:

| Check | Reference FP32 | Fast FP32 |
|---|---|---|
| Campaign energy-autograd oracle (`m3_qualification_v1.check_finite_adjoint`, 0/1/2/6 steps, FP64 and FP32 tolerances, plus the chunk/duplicate/rejection checks) | passes | passes; 6-step FP32 max errors 1.2e-7 / 4.8e-7 / 4.5e-8 (fwd / forcing / gate) vs 1.2e-7 / 2.4e-7 / 4.5e-8 |
| Real O6 forcing/gates, 4,096 training rows, error vs FP64 reference operator (rel. norm, fwd / forcing / gate) | 9.4e-8 / 1.0e-7 / 1.4e-7 | 8.4e-8 / 9.4e-8 / 1.4e-7 (both datasets) |
| Real A2 mixer, all parameter gradients vs FP64 (worst rel. norm, excluding the key bias whose true gradient is zero by softmax invariance) | 1.0e-6 OpenAlex, 1.2e-6 MONET | 1.5e-6, 1.6e-6; forward and input VJPs 3.3e-7 / 5.1e-7 in both |
| Whole model, all three arms, both datasets, 4,096 training rows, every parameter gradient vs FP64 model (worst rel. norm) | 1.2e-6 to 4.1e-6 | 1.2e-6 to 4.0e-6; M256 coordinates bit-identical |

FP64 versions of the fast operator and mixer agree with the FP64 reference to 1e-14 or better, so these differences are FP32 rounding, not a change in the equations.

## Trajectories: 100 real updates per arm

Same sampler seed and a fixed rank order, so every variant sees identical events. The noise floor is the reference started from initial weights moved by one FP32 ulp in random directions. Coordinates are 4,096 fixed training rows under reference serving arithmetic.

| Arm | Dataset | Ref rerun | Floor: param drift / kNN-15 overlap | Fast: param drift / kNN-15 overlap |
|---|---|---|---|---|
| O6 | OpenAlex | bit-identical | 16.9% / 70.4% | 14.7% / 73.4% |
| A2 | OpenAlex | bit-identical | 15.9% / 77.0% | 13.7% / 79.3% |
| M256 | OpenAlex | bit-identical | 11.8% / 82.1% | 9.8% / 83.7% |
| O6 | MONET | bit-identical | 17.3% / 42.6% | 15.0% / 46.1% |
| A2 | MONET | bit-identical | 23.5% / 36.6% | 20.9% / 38.9% |
| M256 | MONET | bit-identical | 14.2% / 43.2% | 12.5% / 48.0% |

Fast stays at or inside the floor on every arm and dataset. It also reruns bit-identically: a second fast run matched the first on every metric, so the exact-resume parity tests stay meaningful. A2 consumed its usual single GradScaler overflow at update 0 in every variant.

## Speed and forecast

Steady seconds per update, measured in the same process while the P2 cost task shared the GPU:

| Arm | Reference | Fast | Ratio |
|---|---:|---:|---:|
| O6 | 0.299 | 0.061 | 4.9× |
| A2 | 0.143 | 0.063 | 2.2× |
| M256 | 0.036 | 0.033 | 1.1× |
| Paired six | 0.955 | 0.313 | 3.05× |

Applying that ratio to the review's unshared 0.666 s gives about **0.218 s per paired-six update**, an estimate that the controller should re-measure. Variable GPU-hours, with 1.25 headroom in parentheses:

| Common horizon | Variable | With 1.25 headroom |
|---:|---:|---:|
| 59,626 | 3.61 | 4.51 |
| 80,000 | 4.85 | 6.06 |
| 100,000 | 6.06 | 7.57 |

This still does not fit the original 2-hour card. At 59,626 it fits within the ≤6-hour selected branch the review mentions, before consumers. The remaining cost is mostly the shared path every arm pays, about 0.02 s per arm-update unshared. Of that, about 9 ms is the registered FP32 post-trunk GEMMs (forcing, query, skip, M256 mixer, decoder) running SIMT SGEMM with TF32 off. Going lower would need a precision decision (for example TF32 or FP16 post-trunk), which belongs to the registration and not to me.

## Suggested adoption

1. Register an execution choice: `SlotOperator4` for O6, the compiled split-K A2 mixer, and outer-product gates, with every other definition unchanged. Use the same implementation for training, rank refresh, serving and export, so arms stay comparable.
2. Qualify it with the campaign's own fixed-case checks (energy oracle, real-case VJPs vs FP64, whole-model parameter gradients) and a short paired run against a one-ulp noise floor, on both datasets.
3. Re-measure the six-arm cost under the controller, then apply the horizon selection rule with the new forecast.
4. `torch.compile` adds a one-time compile per process. In my 100-update runs, the first fast run cost about 1.5 s (O6) and 7 s (A2) more than the warm rerun, which suggests compilation does not repeat as row counts vary. I did not count recompiles directly, so the controller should check that, including across a rank refresh and a resume.

Nothing in the campaign tree, queue or ledger was changed. The sandbox used roughly 25 minutes of shared GPU wall time between 02:00 and 02:25 UTC on November 2. That overlapped the end of P3's OpenAlex fit and the P2 cost task, and sits outside B accounting.
