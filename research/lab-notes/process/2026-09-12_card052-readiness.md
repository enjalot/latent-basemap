# Card052: fixed PCA-target continuation is ready for device admission

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/substrates/card052-global-pca/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card052-global-pca-tether.md`, `gsv:/data/latent-basemap/sandbox/card052-code/`.

Motivated by weak broad-distance gains despite local-radius improvements, adapt a globalreference penalty from [DREAMS](https://arxiv.org/html/2508.13747v2) using existing neuralreplay. This is not a replication: fixedaligned/scaled PCA3targets replace DREAMS dynamicallyscaled globalcoordinates. [Parametric UMAP already supports global correlation](https://umap-learn.readthedocs.io/en/latest/parametric_umap.html); our May mxbai correlation-loss divergences remain unresolved, so this does not reactivate or claimnovelty for that branch.

Train-only20KPCAfit/200Ktargetbank, original300KDINOgraph and Card015full3Dparent. Three60Koptimizer-reset continuations atconstantLR.0001:ordinary,weakPCA,strongPCA. CPUinput preparation28.78s;22checks validatecompletebank/target/row/seedidentity andprospectivegates. A preGPUdenominatorcorrection accounts for core's coordinate-summed replayloss: finalweights.00008968459/.00035873836 give intendedinitialpenalties.005/.02. Originalexecutedbuilder/manifest/protocolpreserved, noGPUoutcomes consulted.

Candidateprimary: CPDgain>=.03vsordinary withpositive97.5%pairedinterval (two prespecifiedcandidates) on900disjointnodepairs fromfrozen1800panel. Allsource/sparserecall,continuity,radiusguards mustpass againstBOTHordinarycontinuation andoriginalparent. Full1.62Mshared-nodepair metrics are descriptive; GS is not percentinformation. Weakerselected ifbothpass; no shuffledtargetcontrol or PCA-specificcausalclaim.

Runtimea5bfc9e freezes407Pythonfiles; no corechange. Realdevice replay/radius midstep+epochresumetwins and full300K500/3500throughput admission remainmandatory.4500scard/1350sarm,VRAM30GiB/RSS16GiB, originaldeadline; queuedafter051and035retry. CPUscore/audit each1800s, isolated fromGPUstage. Onlydevelopmentlicense ifpassed, no publicreplacement.
