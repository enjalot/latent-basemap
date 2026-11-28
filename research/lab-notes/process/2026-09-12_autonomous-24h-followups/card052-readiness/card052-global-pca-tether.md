# Card052 — can a weak global PCA target improve an established 3D map?

Registered September12 during the existing autonomous24h window, before any052training or outcomes. CPU preparation now; GPU only after051terminal and actual device/cost admission. Wholecard4500s including canaries/preflight/retries/controller; all3arms must fit at their full60000successfulupdates within remaining01:52:44UTC deadline. Perarm<=1350s, globalVRAM30GiB, RSS16GiB, bothleases. No dose truncation, no new embeddings or graph. CPU score/audit separate.

## Motivation and relationship to earlier work

Our half-strength local-radius maps improve density fidelity, but Card048's broad pairwise-distance correlations barely change. DREAMS regularizes neighbor embeddings toward a scaled global PCA layout: https://arxiv.org/html/2508.13747v2 . Its default is a nonparametric t-SNE loss with dynamically scaled PCA coordinates; this card is a neural fixed-target adaptation using our existing replay hook, not a replication. Parametric UMAP already offers a global distance correlation loss: https://umap-learn.readthedocs.io/en/latest/parametric_umap.html . Our historical May mxbai log1p-correlation attempts diverged at weights50,5,.1 and lowerLR (latent-labs process2026-05-09 and atlas guide). We will not call global regularization new or reactivate that unresolved Pearson branch here.

## Fixed candidate construction and matched continuation

Use original300KDINO1536fixed15graph, original full radius array and Card015actual_full3d60000-step checkpoint. It is a same-graph established3D parent, not the final2M demo. Three new60000-step optimizer-reset continuations atconstantLR.0001,seed42,batch16384,pos.1,rankwindow75000,fneg1,tanh4,binarytargets,full-radiusHookC. Same warm weights and defaults; only global target weight changes. Arms: ordinary(no replay), weak_PCA, strong_PCA. Existing core unchanged in an isolated worktree; snapshots20/40/60K and genuine resumable checkpoints.

Fit centered PCA3 on a fixed20000-row training-only subset, seed52052, using exact stored normalizedFP16input promoted toFP64. Fit no heldout inputs. Take an independently sampled200000-row bank from that same300K graph. Project PCA on its exact stored inputs; choose rigid alignment, mean and RMS from the trained parent's CPU projections of those bank inputs. Freeze these targets and all IDs/bytes before training. Alpha and alignment are fixed during training; this intentionally differs from DREAMS dynamic alpha. Preserve PCA eigenvalues/eigen-residuals/orthogonality/training-explainedvariance and all fit/bank IDs. Two banks have identical inputs/targets; replay fraction.05 =819rows/update, independent replay RNG seed52052.

Let M be mean coordinatewise squared parent-to-PCA-target error on that trainingbank. Freeze weakweight=.005/M and strongweight=.02/M, so their initial bank-mean added penalties are .005/.02. This is a transparent loss-value scale, NOT gradient matching or a guarantee of equal influence underAdam. Stop if M<=1e-8/nonfinite. No coefficient selection based on heldout outcomes. Report the raw/weighted target residual and displacement. No shuffled-target arm: this pilot tests operational global/local tradeoffs, not whether PCA-specific information is the sole causal mechanism. Stronger strength is a second prespecified candidate, not a post-hoc rescue.

## Fixed evaluation and gates

Original250Kreference, all9 heldout common queries, exact15 encodertruth, tie-aware B250/B2000, fixed original radius deciles and1800 continuity panel. All3newheads AND originalparent scored with identical FP32 CPU input/forward contract. Preserve per-query recalls/radii/coords, source and sparse decile results.

Primary global endpoint: Spearman correlation of high-D and3D Euclidean distances on900 disjoint node pairs. Freeze a seed52053 random permutation of the existing1800panel and pair consecutive nodes BEFORE outcomes. Disjoint pairs avoid treating1.62M shared-node distances as independent observations. For each candidate, prospective CPD gain>=.03 vsordinary and positive paired97.5%bootstrap interval (2000resamples seed52054, Bonferroni for2candidateprimarycontrasts). This conditional panel inference is not a corpus or training-seed confidence interval. Report the full1.62Mpair CPD and PCA-reconstruction variance/GS descriptively, without independent-pair uncertainty or interpretingGS as percentinformation.

ALL practical guards vsBOTHordinary and originalparent: equal-source recall loss<=.005, eachsource<=.01, sparse deciles8–10 aggregate<=.005/each<=.01 atB250/B2000; continuityloss<=.005; radiusSpearmanloss<=.01. Report all contrasts even if global endpoint fails. If bothpass, primarychosen candidate is the WEAKERweight; stronger stays supportingdevelopmentresult. A pass needs a later freshquery/fullcorpus confirmation before demo use. No stability/cluster-semantics/banding claim from CPD alone.

## Engineering admission

CPU PCA/input/row-target checks and actualdevice replay/radius/resume canary must pass. Prove parentwarmidentity, wrongarm/weight/bankreject, midpoint+epochboundary bitwise resume, all3arms diverge; replayoff path unchanged. Use exactreal300K 500/3500-update throughput with checkpointing to admit unchanged3x60000 plusreserve. No scientific outcome if incomplete; charge failedattempts and retain checkpoints. Never touch an active earlier runtime. Root owns training and CPUscoring; runner weeklylimited.

### Pre-GPU denominator correction, September12 21:24UTC

Existing core replay takes the row-summed squared error, then averagesrows. The intended.005/.02initialpenalties therefore use weights .005/(3M), .02/(3M) whenMdenotes the originally described coordinatewiseMSE. Preserve originalprotocol/inputmanifest/executedbuilder under the inputs penalty-definition-v1 directory. AllPCA/row/target/modelbytes unchanged; onlyprospectiveweights dividedby3 beforeanytraining. No outcomes consulted and no thresholds changed.
