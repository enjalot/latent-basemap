# W4: width-4096 global 3D network, stopped at the forecast

**Recipe.** `UC_W2048_D3`'s registration cell (`capacity-dimension-v1`, `openalex-A4000000-w2048-d3-s42`): same 4M training rows, graph, `controlled_config`, 650,874 updates, seed 42 and rank policy, checked field by field against the width-2048 fit receipt; only `hidden_dim` changed to 4096. Input hash matched the graph's. Pinned environment.

**Forecast.** At update 40,000 (6% of the schedule), 18.8 updates per second, so the full fit forecasts 9.82 GPU-stage hours, past the 6-hour limit. The width-2048 fit ran at 62.9 updates per second (2.87 hours). Per the plan the fit was stopped, not shortened. The checkpoint at update 40,366 is kept at `gsv:/data2/latent-basemap-research/ruler-20261109/w4/fits/openalex-A4000000-w4096-d3-s42/`. Cost 0.61 GPU-stage hours. MONET was not attempted.

**Reading.** No evidence on whether topic retention keeps climbing with width. Two launches before this one failed in seconds (a missing `uv` path in the systemd environment, and a parameter count taken before the network was built); neither reached training.
