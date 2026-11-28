# S2: the query encoder (DenseOn)

Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/s2.py`. Model `lightonai/DenseOn` at the export's revision `cb9947eb…`, downloaded to `gsv:/data/hf` (public; no token used). ModernBERT, 22 layers, CLS pooling, 569 MB weights.

## Checks on the produced embedding, not on the call

- **Prompts:**
  - Read from the model's own `config_sentence_transformers.json`: `query: ` and `document: `.
  - They match `export.json` and the metadata parquet's recorded contract.
  - The prompted call equals encoding the literal `'query: ' + text` (cosine 1.0000).
- **The model has no Normalize module.** Its raw output norm is about 42, so the service L2-normalizes. The stored vectors were normalized the same way at export.
- **Output:**
  - Dimension 768, unit norm after normalization.
  - The query prompt changes the output: cosine 0.62 to 0.63 against the document prompt and 0.68 against no prompt.

## Time per query (CPU, one query at a time)

Torch 2.15 (CPU wheel), float32, sentence-transformers 6.3. Each number is the median over three repeats of 50 queries. Each repeat started after other processes used under 1 core in three consecutive 3-second readings, from /proc process counters.

- Background measured: 0.17 to 0.33 cores before each repeat, at most 0.58 during.
- Spread of the median across repeats: at most 0.8 ms.
- Query texts are titles of works outside the population, chosen by token count (prompt excluded), 50 per length.

| Threads | ~5 tokens median / p95 | ~20 tokens | ~60 tokens | Resident memory |
| ---: | --- | --- | --- | ---: |
| 1 | 38.6 / 39.5 ms | 61.7 / 64.4 ms | 124.5 / 130.9 ms | 0.95 GiB |
| 4 | 19.2 / 19.9 ms | 27.1 / 28.0 ms | 48.6 / 50.8 ms | 0.94 GiB |
| 8 | 16.9 / 19.4 ms | 19.5 / 19.9 ms | 29.0 / 31.5 ms | 0.95 GiB |
| GPU (RTX 5090), reference | 3.6 / 3.7 ms | 3.8 / 3.9 ms | 4.1 / 4.7 ms | 0.59 GiB allocated |

- **A 1 GiB, 1 to 2 vCPU server encodes a typical 5 to 20-token query in 40 to 60 ms.** Four threads halve that; eight help mainly at 60 tokens.
- One query per core per 40 to 120 ms means about 10 to 25 typed queries per second per core, before search.
- The GPU is 10 to 30 times faster per query but is not needed at this rate.

## Do typed queries land in the right place?

**Title as query.** 500 random works; each title encoded with the query prompt and searched exactly against all 18.27M stored vectors (title plus abstract, document prompt):

| | share |
| --- | ---: |
| the work itself is first | 92.8% |
| in the top 10 | 97.0% |
| in the top 100 | 98.0% |

- Typed text lands on the right paper far more often than the title-versus-title-plus-abstract mismatch suggested.
- Of the 10 works outside their own top 100, 8 have generic titles ('Reviews', 'BOOKS', 'In Memory of', 'CONCLUSION', …).

The label-proxy reading of typed search (subfield and topic names as queries) is in S3.
