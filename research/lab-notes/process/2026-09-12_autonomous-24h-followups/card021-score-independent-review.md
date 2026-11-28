# Card021 independent review

**The development candidate passes its frozen gates.** Independent audit3494/3494 passes,7.19CPU seconds and733MiB peak RSS, using two threads. No scorer or result correction was needed.

The fixed1% leaky output blend improves selected-pile expectedB15 by .12987 versus the matched ReLU blend, paired95%CI [.10513,.15411]. PileB250 is unchanged against both controls. Common equal-nine B250 is .767354 versus teacher .767697, and every source, sparse-decile, continuity and native-movement guard passes against its specified control. All common guards also pass under worst-case ordering of boundary ties.

All saved reference/query/survey blend coordinates match the specified computation exactly: start from nativeFP32 model outputs, blend inFP64, then serializeFP32. Independent actual teacher/ReLU/leaky CPU inference on all88 selected pile rows plus nine fixed common queries reproduces the saved two-model blends bit-for-bit. This verifies the actual input/PCA and inference path on the targeted rows, not just an arithmetic toy. The audit also independently recomputed selected-pile tie expectation/min/max/deterministic recall, direct common-reference rank spots, full continuity, all aggregate/source/sparse guards and paired CIs, the original reference RMS radius, native movement and pair separations.

The native leaky-blend movement mean .002688 and p99 .009972 pass on the fixed common queries. These figures do not guarantee every point in the full corpus. All88 selected leaky-blend outputs are distinct afterFP32 serialization, versus an83-point exact tie under the ReLU blend. The smallest positive leaky pair separation is5.23e−6 native units; median separation is approximately.000476, only1.84e−5 of the reference RMS radius. Thus numerical neighborhood ordering is restored at a microscopic map scale; visible separation at an ordinary display zoom or removal of global bands has not been demonstrated.

This is one prospective coefficient on previously examined development data, with a correlated selected88-row pile. It is a two-model output recipe; GPU inference precision, end-to-end throughput and full-corpus behavior remain unmeasured. A passing candidate can support the next costed confirmation/projection decision, not automatic demo replacement. Card019's unblended negative global result remains unchanged, and the reserve was not opened.

Receipts: `card021-score-independent-audit.json`, `card021-score-independent-audit.log`; reproducer: `audit_card021_independent.py`.
