# existing — root interpretation

The unchanged historical width1024 global3D model exports to14,189,695bytes, consumes only canonical query vectors and packaged weights, and remains stronger on common utility than every newly fitted student so far. It is an existing4M-direct-support model with650874 inherited updates, not a new2M fit. Its actual CUDA256 realization is scored here. The original historical CPU4096-versus-export CUDA256 query tolerance checks failed for both sources; those failures remain recorded. The repaired audit shows exact source/export equality under matched CPU256 and CUDA256 execution, exact original CPU4096 replay of M1 coordinates, and exact replay of the full historical difference. This verifies unchanged-weight export while explaining a combined backend/batch realization difference; it does not turn the failed cross-backend tolerance into a pass or isolate which execution difference caused it. No weights, coordinates, scores or tolerances were changed by the repair.

Intervals are unadjusted pointwise95% paired-family bootstrap intervals from4096 exposed development families. One fit per recipe; no seed-robustness, held-out confirmation, navigation or multiplicity-adjusted claim. Both sources use the same6656panels and2M/4Mreferences. Source-neighbor tables are training/evaluation artifacts only; placement reads canonical query vectors and a compact package.

Selected paired contrasts, percentage points:

| Contrast | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/EXISTING_W1024_D3__none/2000000--minus--openalex/UC_W2048_D3/2000000 | -1.7708 [-2.3210, -1.2467] | -0.4574 [-0.9326, 0.0195] | 0.4264 [0.0407, 0.8138] |
| openalex/EXISTING_W1024_D3__none/4000000--minus--openalex/UC_W2048_D3/4000000 | -1.8815 [-2.4577, -1.3249] | -0.4492 [-0.9473, 0.0505] | 0.3776 [-0.0195, 0.7796] |
| monet/EXISTING_W1024_D3__none/2000000--minus--monet/UC_W2048_D3/2000000 | -0.7243 [-1.1947, -0.2539] | -0.2555 [-0.6559, 0.1514] | 0.2767 [-0.0358, 0.5941] |
| monet/EXISTING_W1024_D3__none/4000000--minus--monet/UC_W2048_D3/4000000 | -0.7780 [-1.2484, -0.3044] | -0.1530 [-0.5550, 0.2620] | 0.2002 [-0.1090, 0.5176] |

Full point estimates, package bytes and CUDA request latency: [existing-learning.md](existing-learning.md). Numerical verification was performed by the root harness after execution; independent review is limited to registrations and scalar claims.
