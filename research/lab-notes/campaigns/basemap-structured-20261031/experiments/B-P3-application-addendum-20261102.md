# P3 application evidence: full indexes and payloads complete

Updated 2026-11-01 23:15 EST. This addendum updates the application status in the [scientific report](B-P3-two-dataset-results-20261101.md); its scientific findings are unchanged.

**What did we test?** All eight original half/final L/S products across OpenAlex and MONET, using each complete 1M-reference index and all 4,096 queries at all six budgets. The consumer checked 32,768 top-15 query results against the saved exact profiles and 196,608 response payload round trips. These are saved-model application checks; no model was retrained.

**What changed?** P3-FINAL-02 is closed by [independent review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p3-final-02-closure-scientific-review-v1.md). Full consumers completed in 76.626480 CPU-seconds for OpenAlex and 76.628325 for MONET, with zero GPU use. Earlier cost prefixes are separately charged. The review added 0.137593380 measured CPU-seconds, charged once.

**What did we learn, and how certain?** The actual compact reference cache is 12,000,128 bytes per product. Counted canonical artifacts, selected project sources and a serialized index total 84.220–84.307 MB per product. The four-product file/source union plus four serialized indexes is 288,910,455 bytes for OpenAlex and 288,910,599 for MONET. These are serialized artifact totals, not simultaneous RAM, a minimal package, or a complete Python/PyTorch/SciPy installation. Indexes were measured and retired; size/hash evidence remains. Known fitting-information unions are 1M and 7M respectively, the latter including the audited disjoint 6M PCA fit. Upstream encoder information remains unknown.

**What remains unanswered?** P3-FINAL-01, inclusive process launch through the first checked output, remains queued for both datasets. Existing placement timings begin at canonical 768D input and exclude upstream encoding/PCA, network and browser costs. Whole-card completion and promotion are not claimed here.

**What observation distinguishes the remaining explanation?** Compare the new parent-launch timestamp with the first checked-output timestamp from each original saved product; this measures interpreter/module startup omitted by the earlier child-entry timer. It requires no retraining and changes no scientific endpoint.
