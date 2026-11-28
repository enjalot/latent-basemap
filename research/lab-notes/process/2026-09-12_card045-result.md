# Card045 — tokenizer round-trips can substantially move Chinese embeddings

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card045-text-format/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card045-score.json`.

A controlled CPU probe compared 48 fixed stored short chunks (16 each Chinese, Japanese and Vietnamese) under three conditions: their stored text, an mBERT encode/decode round-trip, and a partial inverse that removes spaces between adjacent CJK characters. Selection favored naturally formatted CJK text and excluded explicit unknown-token markers. These are eligible short stored chunks, not recovered raw source documents or a representative sample of the whole corpus.

| Language | Mean cosine to stored-text embedding after decode | After partial inverse | Anchored-map movement after decode → inverse |
| --- | ---: | ---: | ---: |
| Chinese | 0.81285 | 0.98531 | 0.46051 → 0.02631 |
| Japanese | 0.91817 | 0.98764 | 0.06420 → 0.05947 |
| Vietnamese | 0.99864 | 0.99864 | 0.000162 → 0.000162 |

Movement is distance from the same text's native-condition projection divided by the fixed S0 radius 17.47585. It is not a fraction of the original pairwise distance. Chinese paired cosine improvement is +0.17246 (95% bootstrap interval [0.13737, 0.20783]); paired anchored movement changes by −0.43420 [−0.64250, −0.23550]. Decoding increases Jina token count by 1.528× on average for Chinese and 1.293× for Japanese.

Japanese cosine improves by +0.06946 [0.05177, 0.08807], but its map-movement change is not established: −0.00473 [−0.08050, 0.07855]. The frozen head's Japanese mean movement actually increases slightly. Closer encoder vectors do not guarantee closer map coordinates. Vietnamese is barely affected in this panel; its partial inverse is identical to decoded text by construction and is not an independent treatment.

The cached Jina nano retrieval model ran with the document prompt, CPU FP32 and effective maximum length 8,192. All 147 encodes fit without truncation; three repeated native inputs were bitwise equal. Encoding took 26.52 s elapsed wall time (102.39 s accumulated service CPU time), with no GPU use. All model files and inputs were hashed. The tokenizer's direct backend matched all 48 encode/decode results; a generic library warning did not imply a different tokenizer implementation. An independent 374-check audit reproduced identities, arithmetic, paired intervals and all map projections via FP64 forward calculations.

A separately labeled historical comparison found current native encodings nearly match the actual stored 30M embeddings: minimum cosine 0.9999393, median 0.9999993 across the 48 rows. This supports compatibility for this probe, not a cryptographic reconstruction of the old execution environment.

The finding supports fixing future chunk construction and testing raw-document preservation. It does not prove improved retrieval, explain Card004's language-update losses, measure corpus prevalence, or establish a map promotion. Removing CJK spaces is only a diagnostic partial inverse: it cannot restore lost unknown characters or punctuation. No existing corpus or GPU queue was changed.
