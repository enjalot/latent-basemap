# W1 — warm global refinement probes

Every warm recipe loses R0.1% against the unchanged 14.19 MB E1 function in both sources and reference tiers, with adverse paired intervals throughout. MSE loses 4.341–6.473 percentage points; standard-dose ranking loses 4.124–5.700 points. Warm MSE leaves R1% unresolved in all four cells, reduces the MONET tail, and leaves OpenAlex tail changes unresolved. Warm initialization alone does not make this coordinate-distillation recipe a coarse improvement.

Standard-dose ranking improves R1% and Tail10% relative to warm MSE in all four cells. R0.1% improves in MONET but is unresolved in OpenAlex. Against unchanged E1, standard-dose ranking improves the OpenAlex R1% and both sources’ tails, while MONET R1% remains unresolved. Lowering the ranking coefficient tenfold loses R1% and tail performance relative to standard dose in all four cells, loses R0.1% in MONET, and leaves OpenAlex R0.1% unresolved. These are recipe/dose comparisons, not evidence for a unique generalization mechanism.

Common point utilities are 0.813597 for warm MSE, 0.815009 for low-dose ranking and 0.819238 for standard-dose ranking, all below unchanged E1 at 0.830782. No new arm meets the strict criterion against M1. Standard dose is the more informative ranking setting for a next controlled anchor comparison because it preserves the strongest broad-recall/tail gains among these probes; its selection is exposed.

| Paired difference | R0.1% pp [95%] | R1% pp [95%] | Tail10% pp [95%] |
| --- | ---: | ---: | ---: |
| openalex/W14_RANK1_PB__none/2000000--minus--openalex/EXISTING_W1024_D3__none/2000000 | -4.3343 [-4.8405, -3.8216] | 0.8154 [0.3971, 1.2354] | -1.2354 [-1.5739, -0.8936] |
| openalex/W14_RANK1_PB__none/2000000--minus--openalex/W14_MSE_PB__none/2000000 | 0.1839 [-0.0977, 0.4574] | 0.9115 [0.7633, 1.0628] | -0.9554 [-1.0889, -0.8317] |
| openalex/W14_RANK1_PB__none/4000000--minus--openalex/EXISTING_W1024_D3__none/4000000 | -4.1243 [-4.6598, -3.5840] | 0.6966 [0.2507, 1.1523] | -1.1865 [-1.5348, -0.8447] |
| openalex/W14_RANK1_PB__none/4000000--minus--openalex/W14_MSE_PB__none/4000000 | 0.2165 [-0.0700, 0.4997] | 0.8805 [0.7340, 1.0286] | -0.9212 [-1.0547, -0.7959] |
| monet/W14_RANK1_PB__none/2000000--minus--monet/EXISTING_W1024_D3__none/2000000 | -5.6999 [-6.2451, -5.1660] | 0.2165 [-0.1318, 0.5745] | -0.8219 [-1.1019, -0.5436] |
| monet/W14_RANK1_PB__none/2000000--minus--monet/W14_MSE_PB__none/2000000 | 0.7731 [0.5143, 1.0270] | 0.3809 [0.2425, 0.5192] | -0.3109 [-0.4215, -0.2035] |
| monet/W14_RANK1_PB__none/4000000--minus--monet/EXISTING_W1024_D3__none/4000000 | -5.4915 [-6.0400, -4.9561] | 0.1286 [-0.2246, 0.4883] | -0.6966 [-0.9668, -0.4248] |
| monet/W14_RANK1_PB__none/4000000--minus--monet/W14_MSE_PB__none/4000000 | 0.6510 [0.3988, 0.8984] | 0.3483 [0.2067, 0.4883] | -0.2360 [-0.3402, -0.1318] |
| openalex/W14_RANK01_PB__none/2000000--minus--openalex/W14_RANK1_PB__none/2000000 | 0.0928 [-0.1611, 0.3483] | -0.7357 [-0.8773, -0.5957] | 0.8643 [0.7438, 0.9928] |
| openalex/W14_RANK01_PB__none/4000000--minus--openalex/W14_RANK1_PB__none/4000000 | 0.0358 [-0.2246, 0.2995] | -0.7682 [-0.9131, -0.6250] | 0.8382 [0.7194, 0.9668] |
| monet/W14_RANK01_PB__none/2000000--minus--monet/W14_RANK1_PB__none/2000000 | -0.4785 [-0.7129, -0.2393] | -0.2897 [-0.4232, -0.1579] | 0.3223 [0.2214, 0.4248] |
| monet/W14_RANK01_PB__none/4000000--minus--monet/W14_RANK1_PB__none/4000000 | -0.4134 [-0.6396, -0.1790] | -0.2458 [-0.3776, -0.1123] | 0.2474 [0.1514, 0.3467] |

Every package is 14,189,695 bytes. Warm CUDA singleton medians range from 4.793 to 5.140 ms for the six new fits. Placement consumes canonical vectors and packaged weights/frame only; encoder/PCA/runtime are excluded from bytes and latency. The frozen training alignment is absent from the request package. All fits have zero clipped updates. Initial E1 tensors/frame/request replay, same-source ranking warmup tensors, raw calibration records and the declared coefficient multiplication passed exact audits. Standard coefficients are 0.02362603518213246 for OpenAlex and 0.020604908064485214 for MONET; lower-dose coefficients are exactly their Python multiplication by 0.1 after the shared clamp, with no second clamp.

All 38 W1 tasks passed. The study used 0.192466 GPU-stage hours, including 0.159006 fit-stage hours. At combined A4/W1 completion, cumulative totals were 4.658386 GPU-stage, 3.977121 fit-stage and 8.348983 CPU-core hours. The two repaired E1 failures remain recorded; there were no A4/W1 failures. Independent scalar claims review passed; root adopts these bounded claims. Numerical verification remains root-owned.

The next proposed study changes the coordinate anchor while holding a fixed source-neighborhood coefficient and all other training controls within each source. It compares the M1 teacher coordinates with E1’s own A coordinates represented in the same fixed loss frame. Both arms start from the unchanged E1 model and use the same new schedule, so their paired contrast can address the anchor choice. It does not continue the current low-value MSE fit unchanged. Exact registration, measured cost forecast, independent registration review and local commits must precede admission.

All [point estimates, intervals, bytes and latency](warm-probes-learning.md) and the linked six-budget/tail CSV remain available. These pointwise 95% family intervals use the original 4,096 development families and are conditional on one fit, with no correction for exposed selection or confirmation claim. New direct support is 2M; E1 inherits 4M support and 650,874 historical updates, and M1 has 4M teacher exposure. This is not a 2M-only information experiment. Both sources, 2M/4M references and all 6,656 panel rows are retained. Sealed rows 255000+, confirmation sets and predecessor reserves remain closed.
