# Card039: one frozen backbone, tiny negative-feature readout

Issued 2026-09-12T15:43:29.558695+00:00 under the existing24h research authority. CPU-only, maximum1800seconds,8GiB,two threads. Current4M GPU training and all admitted queue work remain unchanged. No new fit, new embeddings, hidden-feature bank or fresh reserve. Root owns scoring/audit.

## Distinct question after the compression failures

The successful Card021 microscopic output correction evaluates two differently trained backbones. Card026's simultaneous parameter/slope interpolation failed to match it. Card019's untrained slope.01 swap is also historical evidence, not a result for the much smaller slope below. We now hold EVERY teacher weight and bias fixed and change only the final activation. This isolates the cheapest use of information already present in the frozen backbone before paying for a learned feature adapter.

Archived pile-audit activations contain88 distinct2048D pre-final-ReLU rows for the88 collapsed images; their post-ReLU vectors are all exactly zero. This says information survives to that layer, not that an arbitrary readout recovers meaningful neighbors. The other cases and global map still require retention tests.

Candidate: original12M/PCA7682D teacher, final hidden activation LeakyReLU(slope=.0001), all model tensors byte-identical to the teacher. The slope is fixed as the existing Card021 alpha.01 times Card019 slope.01 BEFORE candidate projection; no slope sweep or coefficient fitting. In exact arithmetic, for a FIXED backbone and output weights, changing ReLU(z) to ReLU(z)+.0001*min(z,0) is equivalent to a1% output blend with that same-weight slope.01 model. It is NOT equivalent to Card021's blend with a finetuned model. Test the algebra inFP64 and actualFP32 output behavior; do not infer quality from it.

Use the existing Card021 confirmation reference/118 failure/general10K query arrays and original full1536 truth. Their reuse is adaptive engineering evaluation, NOT new independent confirmation. Controls: original teacher and confirmed two-head Card021 correction. No Card026 retraining or new control fit. Project both reference and queries consistently with the same fixed candidate and original saved preprocessing contract. Original baseline and two-head arrays must retain model/input/ID hashes and independent audit validity. ExactFP64 low-dimensional retrieval with boundary-tie expectations/min/max, budgets15/250/2000.

## Frozen qualification requirements

All must pass: failure B15 gain>=.03 and pairedCI>0 versus original teacher; failure B15 no more than.005 below confirmed two-head; failure B250 no more than.005 below teacher AND two-head; general B250/B2000 paired95%CIlower>=-.005 versus BOTH controls; each general source withn>=100 loses<=.01 versusboth; native generalmean<=.01/p99<=.05 at original teacher referenceRMSradius.2000paired query bootstrapsseed39039. This is one prospective candidate, no alternate promotion from distinct-coordinate counts or lower MSE.

Persist exact unchanged teacher state plus explicit activation metadata as an inference recipe, not a trained checkpoint. CPU canaries: zero-slope bitwise baseline; all state tensors unchanged; actual reload/forward; frozen-weight FP64 identity; positive final branch unchanged, negative branch altered, finite inputs/outputs. Independent audit recomputes every failure query's reference ranks plus12 fixed general queries, all paired intervals/source guards/movement and candidate metadata. Retain failed results honestly. A pass would warrant GPU implementation-cost/fresh-row checks, not immediate public replacement.

This follows the broader adapter literature idea of reusing a backbone, but is our simple last-activation probe, not Houlsby/Rebuffi/CLIP-Adapter. Their classification results do not imply stable visualization. If this fails, a small learned residual readout from pre-final hidden features remains a distinct, costed follow-up; no automatic training is admitted by this CPU card.
