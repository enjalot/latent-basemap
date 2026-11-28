# 2026-09-08 — Efficiency tranche-2: corrected verdicts + the two leads promoted

**Machine:** gsv
**Assets:** [follow-up review](2026-09-08_efficiency-followup-review.md) + [audit](2026-09-08_efficiency-followup-audit.json); receipts `gsv:/data/latent-basemap/sandbox/{exp-a,exp-b/b1-rescore.json,exp-c1-gradcheck.json,c1-bench.json,exp-e1-ladder.json}`; instruments `eval-common` + `eval-common-v2`; scripts `experiments/sandbox/{exp_a_train.py,exp_b1_rescore.py,exp_c1_gradcheck.py,run_c1_bench.sh,exp_e1_ladder.py}` + `basemap/pumap/parametric_umap/{datasets/edge_list_dataset.py,core.py}` (grouped-neg + endpoint-reuse wiring).

The [follow-up review](2026-09-08_efficiency-followup-review.md) found three of the first-tranche verdicts flawed (A invalid, B cohort-gate wrong, C not-in-production). This tranche executed the corrected allocation (A1/B1/C1/E1 + D ops), on the RTX 5090, one pilot at a time under the shared flock, with a gradient/faithfulness check gating each. Three of my own bugs surfaced and were fixed en route (see "Bugs caught").

## Corrected verdicts

- **A1 — alternating (STOP, valid negative).** First run was invalid — `optZ` bound the fixed-teacher Z (same-line-comment bug), Z never moved. Reviewer repaired ownership + added a runtime assert + regression test. Corrected run (canary confirmed Z moves 10.000→10.020): direct **0.8596** / fixed-teacher **0.5825** / alternating **0.4391** (B2000). Alternating is a real negative — below both the direct control and even a fixed free-Z teacher, at 1/3 wall. The neural head's inductive bias + a full free-Z budget beat the proximal-tied half-budget alternating. Branch ends for this recipe. (A1 heads not persisted — moot for a STOP.)
- **B1 — compression (PCA768 PASSES).** exp_b/rescore_b_v2 computed the cohort gate as min_c(base)−min_c(cand); the registered guard is max_c[base(c)−cand(c)]. Recovered+persisted the real PCA basis (CUDA eigh — CPU eigh flips signs; all arms v1-faithful) and rescored on the powered v2 with per-query paired diffs: **PCA768 B2000 aggΔ +0.0008 (paired CI [−0.0028,+0.0042] straddles 0), worst-cohort loss 0.008 @ cc12m (≤0.01) → PASS**; PCA384 aggΔ +0.0072, worst-cohort 0.0172 → FAIL (stop at 768). The review's v1 0.0254-megalith was the underpowered-cohort + min-vs-min artifact. PCA768 IS geometry-safe; value is residency (~8% wall, not speed).
- **C1 — endpoint reuse (PROMOTE).** The first-tranche "grouped adopted 1.42×" was wrong: the deployed grouping only repeated source IDs and never wired the unique-endpoint forward/gather that produced the speedup. Wired ACTUAL reuse into the production path (DeviceEdgeSampler.endpoint_reuse + core reuse branch, gather preserves pair multiplicity). Gradient-neutral (production-path check: 1-step mean weight diff 8.2e-6 fp32 round-off; exact float64 6.66e-16 in exp_c_verify). Production benchmark (champion+rankneg125K, device_int8, seal-v2):
  - ungrouped 0.8602 / 385s / 53.14 it/s
  - grouped-only 0.8586 / 390s / 52.93 it/s — **grouping alone = NO speedup**
  - grouped+reuse 0.8570 / 286s / 73.45 it/s — **1.348× real elapsed, 1.382× it/s, Δquality −0.0032 → PROMOTE**
  The speedup comes from REUSE (forward unique endpoints once); grouping only ENABLES it. 1.35× ≈ 26% real elapsed saving — below the microbench's 1.42× because rankneg/int8/optimizer overhead doesn't reduce. **Adopt grouped+reuse together for new fresh runs** (grouping alone is inert; both env-gated: GROUPED_NEGATIVES + ENDPOINT_REUSE).
- **E1 — cross-rung ladder (the scale reframe).** On the 8,661 queries excluded from BOTH the 6M+12M draws (1,443/1,999 — matches audit), original-D truth, fixed B=2000, each head's correct preprocessing: 2M **0.8712** / 6M **0.8734** / 12M **0.8745**. Scale gains ~+0.002/rung-doubling — the own-truth ladder (0.855→0.876→0.880) was inflated by the inspection budget doubling 6k→12k. **Further scale rungs on the current recipe buy marginal placement fidelity; the value case for bigger maps shifts to coverage/composition + demo scale, not measured quality** (owner's call). 12M-2D dual-ruler: own-truth v2 FFR 0.87958 / reception 0.8637 (inflated) vs common-evaluator 0.8745 (honest).
- **D — no GPU; evaluator-ops fixed:** the 12M score's only GPU op (val projection) moved to CPU so evaluator scoring runs off-flock (not holding the GPU during CPU faiss); val subsampled 200K→5000 (the 200K×disc12000 reception was hours).

## Bugs caught (via the review's faithfulness discipline)

- CPU-eigh flips PCA eigenvector signs vs exp_b's CUDA eigh → B1's first rescore collapsed pca768/384 (v1-faithful=False, aggΔ 0.63). Fixed to CUDA refit.
- E1 first run fed the 6M/12M heads eval-common-train's PCA basis instead of their own 6M-draw basis → collapse to 0.08. Fixed to each head's saved preprocessing.
- Flock antipattern: the 12M evaluator held the GPU flock during a CPU reception (blocking A1). Fixed to CPU/off-flock.
- (And the review's three: A optZ ownership, B min-vs-min, C grouping-without-reuse.)

## Net

The two leads the review kept both PROMOTE under correct methodology: **C1 grouped+reuse (1.35× real, quality-neutral)** and **B1 PCA768 (geometry-safe, residency)**. A and D are confirmed dead. E1 reframes scale as coverage-not-quality. Standing: persist heads/coords every pilot; grouped+reuse (together) default for new fresh runs; eval-common seal-v2 + eval_common.py the common decision instrument; PCA768 the residency substrate.
