# M3: all three OpenAlex training arms complete

**2026-11-02 06:13 EST. Five of six fits complete; the scientific comparison remains unfinished.**

OpenAlex M256 reached **59,626 successful updates in59,644 attempts**, with18 AMP skips. Both original50,000/final products retain models, complete1M-row3D coordinates and exposure records; those six export hashes and the history hash were authenticated. MONET M256 has started while OpenAlex reference truth continues on CPU. [Evidence](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-first-MLP-control-complete-v1.json).

All three OpenAlex implementations now have observed complete-fit costs at the same registered successful-update horizon:

| Arm | GPU-stage hours | CPU seconds |
|---|---:|---:|
| O6 operator | 0.787862 | 2833.099005 |
| A2 attention | 0.890452 | 3201.864419 |
| M256 MLP | 0.512637 | 1842.335148 |

The MLP control costs less to fit in these observations. These are single occupied-stage measurements including producer setup and exports, with independent CPU evaluation alongside training. They are not inference latency estimates, repeated timing distributions or quality rankings. Five completed fits together used **3.893486 GPU-stage hours** for fitting only; the existing receipts own those charges.

What changed? The full OpenAlex training comparison is available for its registered analyses. What did we learn? All three implementations finish the intended horizon, with different observed training costs. How certain are we? Counters, exports and receipt costs are auditable; quality and mechanism evidence are still pending. The original matched profiles, tail/cohort uncertainty, exposure checks and fitted-state mechanisms will determine whether extra computation buys useful geometry. Full serving/payload evaluation and independent completion review remain required. Promotion is unassessed.
