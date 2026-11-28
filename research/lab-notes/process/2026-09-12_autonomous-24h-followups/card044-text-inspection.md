# Card044 — content inspection of fixed cross-language examples

CPU-only follow-up to Cards041–043 and the fixed neighbor-motion examples, September12,2026. No training, fresh confirmation access, quantitative promotion gate, or change to existing gates.

Inspect the three previously sampled examples each for Vietnamese, Japanese and Chinese, including their15 encoder-truth references. Selection is fixed by the published example JSON, not by reading texts or selecting new movement extremes. Recover global rows through the actual jina30m embedding manifest's BLOCKS order and sorted source parquet order. Validate selected embedding rows against the sealed normalized vectors, labels and global IDs. Record source file fingerprints, text hashes, producer/manifest hashes, the3000-character input truncation and all join assumptions. This is a manifest-derived text association; it does not cryptographically prove historical embedder execution or replace a re-embedding check.

Use bounded Arrow batches and two CPU threads, MemoryMax8GiB, RuntimeMax1200s. Full recovered texts remain in the local analysis artifact. Public summaries should paraphrase content and link numeric row IDs instead of copying the corpus into GitHub.

For each query and its cross-population references, record: apparent language/script, substantive topic, whether relevance is identifiable from the embedded text excerpt, and an interpretation with confidence/uncertainty. Distinguish semantic relation from lexical/format overlap, nonlinguistic strings, mixed-language content, possible duplication and source-label mismatch. Source language labels are corpus provenance, not a verified per-chunk language annotation. The model's512-token limit can expose less than the stored3000-character prefix, so do not claim complete model-visible content without tokenization verification.

This is exploratory human/model reading of nine examples, not a representative estimate or objective multilingual semantic ground truth. It may motivate a later labeled evaluation or metadata audit; it cannot justify relaxing the original retrieval guards.
