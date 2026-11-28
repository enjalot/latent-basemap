# Optimizer decay: a lead to audit, not an established band cause

September12,04:32UTC. CPU inspection only, no new GPUallocation.

The core instantiates AdamW without an explicit weight_decay argument. The actual12M PCA2D epoch10 checkpoint records weight_decay=.01, initialLR=.001, schedulerhorizon2,061,617, and1,901,339completed updates. This proves the saved optimizer setting; it does not rely only on the current PyTorch default.

Reconstructing the fresh ResidualBottleneckMLP(768,2048,2,3,.75) atseed42 gives parameterhash8538783503be70ef, exactly the recordedoriginal initialization. Initial outputbias is[.0198904,.00228262]. For the recorded cosinehorizon, the mathematical decay-only product over2,061,617steps is3.33608e−5, predicting outputbias[6.63560e−7,7.61501e−8], close to observed[6.62274e−7,7.60538e−8]. Relative discrepancy~.2% remains (finiteprecision iterative multiplication/schedule arithmetic not independentlyreproduced yet).

The epoch10 optimizer's output-bias first/second moments are EXACTLYzero. This is consistent with a translation-invariant pairwise objective: that bias receives no useful geometry gradient and is shrunk by AdamW. Its near-zero position is not an independent quality defect, and removing outputbias decay alone cannot repair pairwise geometry. Finalup weights/biases have substantial norms and nonzero moments; the audit does NOT establish that decay caused the88-row inactive region.

Possible next bounded CPUwork: compare identical reference activation statistics and weight/moment distributions across savedladder heads/snapshots, reconstruct integrateddecay with actualschedules, then consider a matched weight-decay intervention only if supported. Different model sizes/doses do not isolate this causal effect. Keep this distinct from the currentlyrunning final-activation pilot.

Primary context: Loshchilov and Hutter, Decoupled Weight Decay Regularization, ICLR2019, https://arxiv.org/abs/1711.05101. Their adaptive-optimizer formulation separates decay from loss-gradient moments. This is not a published explanation of our map bands.
