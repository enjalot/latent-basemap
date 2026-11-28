# Independent closure of the atlas overlap note

October 30, 2026. **ATLAS-1 and ATLAS-2 are closed.** The revised [atlas-overlap-bound.md](../atlas-overlap-bound.md), SHA256 `86169aa1f11a8e66a048286b301e3fb4f22319983128f1c92f6dcfbba750b4b0`, makes both requested restrictions explicit. The [frozen review](atlas-overlap-review.md), its manifest, and the original exact-rational check and receipt are unchanged.

| Finding | Verified change | Status |
| --- | --- | --- |
| ATLAS-1 | The extension now specifies the deduplicated union of individual per-view top-`B_j` lists, retaining declared per-view budgets and full union cost. Every recovered union edge therefore belongs to one of the bounded view graphs. | Closed |
| ATLAS-2 | The six-leaf paragraph now explicitly combines reference filtering with eligibility of every original source-neighbor edge. It no longer suggests that each selected view contains the entire reference population. | Closed |

Reversing just these two text substitutions reproduces the original reviewed file's SHA256. The assumptions, inequalities, selected-view construction and heldout Q/R nonapplication are therefore unchanged. The prior exact-rational construction remains applicable: two selected 2D views recover all seven original source edges with eight total memberships and three nonself candidates per query. No new numerical check was needed or run.

The original review found no substantive mathematical defect under the stated common-population, strict-distance conditions. That conclusion stands. The result remains a necessary-condition and existence argument; it supplies no measured corpus ceiling, learned insertion guarantee, architecture rejection or overlap requirement. The separate source-coverage, selected-view and union measurements retain their declared interpretation and costs.

**No experimental gate is added.** This closure requires no corpus scan, graph rebuild, model load or GPU allocation. Only document and hash checks were performed. [The closure manifest](atlas-overlap-closure-manifest.json) records the exact revised input and preserved review artifacts. M2 and shared-theory records remain untouched.
