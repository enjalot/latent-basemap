# Card019 admission validation repair

September12,04:19UTC. Independent audit arrived as the durable queue started Card019. Root stopped immediately after the genuine GPUresume canary passed, before any production training step was logged. Canary15.4388seconds plus1second aborted production admission charged; original source89e6c40, log, launchreceipt, canary and output folders preserved.

Added validation of ACTUAL applied warm parameter hash against frozen original weights (930b5c26c273afc7), equal actual hashes acrossarms, finite step-checkpoint models and exact state equality with corresponding snapshots, checkpoint freshness, recorded peakallocatedVRAM<30GiB and global currentVRAM<30GiB. Initial globalusage must leave10GiB before launch. No activation, precision, dose, optimizer, graph, data or gate change. Both productionarms rerun fresh under revised source; GPUcanary also reruns and is charged. CPUcanary/core/model unchanged.
