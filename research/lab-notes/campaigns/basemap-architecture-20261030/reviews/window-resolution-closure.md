# Window-resolution scope closure

Independent reviewer `/root/review_p3_unrolled`, October 30, 2026. Revised input SHA256: `ab97a5fa1d43143ceeb7ce840e056f2f8001d458ae5f751aba3b2b82ade843ca`. Response SHA256: `a7cbe22a387ab3b951333071f6468503398f0e54fb173237ce2afd38e3b5c57c`.

**W1 and W2 are closed.** The table now labels draw counts, distinguishes distinct identities, and identifies N/n as a ratio of expected counts. The common-distribution homogeneous illustration remains the scope of that ratio. The N/K bound explicitly averages both query and reference draws and does not claim to hold for every realized count vector. W3 and W4 remain verified; no architecture or experiment gate is added.

The added finite-population expression is correct under the uniform sampling without replacement stated in the preceding paragraph. For integer `0 <= n <= M` and `0 <= M_j <= M`, all `choose(M,n)` subsets of n identities are equally likely. Exactly `choose(M-M_j,n)` contain no identity from window j. Their ratio is the empty-window probability, with numerator zero when `n > M-M_j`. This is separate from the iid visit probability `(1-p_j)^n`; neither formula automatically describes a partition optimized on the same draw.

Verification used symbolic counting and file hashes only. The original review and manifest retain SHA256 `98565c3c271944d3135f32f2545468805f8555783f545fab3442f491de1488d0` and `407b1267ace976ba59149523fd6bed72dd42f007a385860b2d50c6724dd21b6b`. P3 round-one review and closure receipts were also checked unchanged. No numerical experiment or P3 file edit was performed.
