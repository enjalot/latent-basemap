# Card027: cap individual update displacements before more preservation training

Issued September12 09:51UTC under autonomous24h authority. CPU-only, maximum30minutes wall,8GiB RAM,two threads; GPU continues023→025→022 independently. No new training or projection of the full corpus. Root owns implementation/scoring/audit.

## Why this is worth a cheap test

Cards006/007/009/012 learned to preserve their replayed rows but retained long wholly-unseen movement tails. Earlier global output blends reduced displacement while sacrificing much of the arriving-neighbor gain. The image anchored head had small mean drift but a small severe tail. A scalar blend shrinks even already-small, useful updates. Instead project each proposed displacement onto a fixed Euclidean ball: retain small updates exactly and cap large ones. The formula is standard convex projection, not a new optimization theorem; applying it to these two learned maps is our experimental engineering proposal. Sources: Parikh/Boyd2014 §6.5.1 https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf ; LION-tSNE https://arxiv.org/abs/1708.04983 motivates treating stable insertion as a practical mapping problem, but uses a different local-interpolation/outlier mechanism. Existing AlignedUMAP and out-of-core/OOS notes remain relevant. None establishes our quality claim.

## One fixed candidate in each domain

Use ONLY original Card005 image T0/anchored and Card004 Jina S0/anchored heads. No model selection across replay/later continuations. Reuse immutable native-coordinate caches from sharpening-baselines/card006 andcard007 after checking models, IDs, current source data, and deterministic CPU projection spots. Recompute retrieval with exactFP64 distances/tie expectations; do not reuse oldFAISS recall scores.

Let T(x) be frozen native coordinates, A(x) anchored update, and R0 the ORIGINAL fixed radius (image33.6717; text17.475848658125386). With r=A−T and rho=.049*R0, define C=T+r*min(1,rho/||r||), with r=0 handled exactly. FP64 arithmetic then persistedFP32. This caps each displacement at.049R0 in exact arithmetic; it does NOT by itself ensure mean<=.01, neighborhood fidelity, or a useful mental map. Check the actual saved-coordinate bound and report rounding margins. No alignment or rescaling before clipping. No source/language-conditioned routing. No rho sweep. .049 is a prospective margin below the existing.05 movement limit, chosen before computing these new results.

Controls: frozen T, unmodified anchored A, and one fixed native-coordinate global blend T+.25*(A−T). Each candidate/control projects BOTH its own reference and queries using the same expression. The old20K-anchor aligned blend table remains historical context, not the numerical comparator here.

## Fixed development evaluation and decision

Same original image250K/text249987 references, query IDs, full-dimensional k15 truth, and previously exposed image10K/text20K wholly-unseen confirmation inputs. Check all support exclusions against original/final training draws; fresh Card01210K reserve stays unopened. Inputs: reference/quality queries use the established FP16→FP32 L2-normalized contract; confirmation inputs use exact storedFP16 without renormalization for BOTH heads. Freeze cache/input/ID/model hashes and source provenance before scoring.

Score domains separately (no claim that a pass in one transfers to the other). Candidate must satisfy all existing practical criteria from006/007: unseen native mean<=.01 andp99<=.05; each actual saved displacement<=.05; old equal-cohort mean B250/B2000 loss<=.005 and worst old-cohort<=.01 versus frozen; arriving B250/B2000 within.005 of anchored; arriving B250 gain versus frozen has positive paired95%CI (2000seed27027 paired query bootstrap), plus Chinese gain>=.03 for Jina. Report direct clip-versus-global-blend contrasts, per-source/language clipping frequency, quality, movement, and remaining visible/global geometry uncertainties. Preserve original Card004/005/006/007 failed gates; this is a new composed inference map.

If these conditions fail, do not promote based on the movement bound alone and do not retune rho. If they pass, independent arithmetic/distance audit then a separately admitted GPU precision/cost and fresh confirmation test are required before a deployment claim. Two neural forwards per input, storage, and potential compression losses remain practical costs. No new GPU authority is implied by this CPU card.
