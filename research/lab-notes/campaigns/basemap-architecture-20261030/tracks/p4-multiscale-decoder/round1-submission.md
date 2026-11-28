# P4 independent first submission

Frozen for adversarial review at **2026-10-30 03:23:44 UTC**. No other researcher's draft was read before submission. No child agent was spawned. All new artifacts are confined to this track directory.

| Artifact | SHA256 |
|---|---|
| round1-proposal.md | b02b932822ba9cf0c9c9da8250aa3c7a236074b833c716cddec6ca92e1d327d9 |
| math.md | 6ba9b64394a158c4a27d702c7568e2e7b9208e4cca5edbde08a219c9339d5acd |
| sources.md | 838ce7b2305d664aebe12de8ef44b131246925a73f26fe646d4ee9f2de5e7043 |
| cpu_checks.py | 96b953c89a3cc0784c29f809af0e99c66cac3540d7c726cffbd432d7bb8dc9c8 |
| cpu-checks.json | b60d6b66eeb188f4d066142b13b660af430aa9b6861049c80d99fb441a784891 |

Mechanism: jointly train a residual geometric code and its displayed decoder on direct source relationships. Preserve the existing overview by freezing its complete path. A small FiLM state generator shares the decoder across scales; a conditional 64D/low-rank extension shares it across named windows.

Strongest objection: an ordinary source-input residual MLP with the same supervision may explain every improvement, while the hidden bottleneck adds a restriction. Continuous scale in the minimum is deformation allowance, not demonstrated semantic multiresolution.

Next test: joint-code versus fixed-code versus parameter-matched source-input residual, with a static conditionality control and full-source geometry evaluation. The initial joint/fixed comparison still confounds display-driven adaptation with continuing latent updates; the proposal explicitly reserves a display-gradient-stopped, continuing-latent control for the deeper causal test.

Future request: at most 2.5 GPU-stage hours for the first screen; a conditional 5-hour deeper comparison if selected within the **48-hour total portfolio**, not 7.5 hours automatically. No GPU work was performed here. CPU checks were standard-library algebra only, one nice-19 worker, all prescribed thread caps, empty CUDA visibility, 256 MiB address-space cap, approximately 12 MiB resident high water by /proc. No corpus records or model weights were loaded.
