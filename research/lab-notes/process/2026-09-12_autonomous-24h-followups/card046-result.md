# Card046 — original-character chunking utility ready

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/card046-chunker-code/`; [research branch](https://github.com/enjalot/latent-data-modal/tree/research/preserve-multilingual-spans/research).

Commit `6d7a18a` implements a separate local JSONL chunker using tokenizer character offsets. It preserves original characters, document identity/hash, exact character and token spans, stable chunk IDs and deterministic source order. Original token-window and retokenized lengths are recorded separately. Completed output is published atomically without replacing existing files; malformed input or a competing writer cannot expose a partially completed dataset.

Eight tests pass against the pinned local mBERT tokenizer, including CJK/unknown-character preservation, overlap and tail boundaries, original short strings, invalid offsets/windows, CLI equivalence, failed-input cleanup and competing-output safety. The first test attempt incorrectly assumed that English “hello” was one mBERT token. Replacing that boundary fixture with a known single-token character fixed the test; implementation and acceptance thresholds were unchanged. Both attempts are retained.

The default window is 500 original-document tokens with 50 overlap. A window reaching the last token ends iteration, avoiding the old loop's possible redundant overlap-only tail; legacy chunk-count parity is not claimed. Long windows omit whitespace outside the first/last token span, preserve internal characters, and may begin within words. Callers must record tokenizer file hashes, supply real document identity and independently check downstream context limits.

This is CPU implementation readiness, not a retrieval-quality result. Production chunking and existing corpora remain unchanged. Next scientific comparison requires matched raw documents, preserved provenance and independent semantic/retrieval evaluation. It cannot recover text already lost through decoding.
