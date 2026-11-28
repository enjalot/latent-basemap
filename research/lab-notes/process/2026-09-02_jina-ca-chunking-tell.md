# 2026-09-02 — jina-CA chunking: the words-vs-wordpiece tell + resolution

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/substrates/ca-jina-pool/`, `gsv:/data/chunks/communityarchive-tweets/`,
`gsv:/data/latent-basemap/substrates/reddit-jina-pool/`
**Related:** evolbench jina redux (D768 OOD battery), `logs/topics/embeddings.md`

## Context
The jina-CA OOD block needs an 800k-equiv (D768-scale: 400k) Community-Archive tranche embedded to match the
D768 substrate's embedding config. The gate: contamination discipline — a corpus embedded with a mismatched
config is a silent poison (the same class of bug as the D768 T0-membership leak).

## The tell (why an initial "re-chunk" reflex was WRONG)
First read: the D768 reddit OOD came from `reddit-tldr17-chunked-120` (bert-base-uncased wordpiece,
CHUNK_MAX_TOKENS=120, overlap 0.1). CA text on disk (`/data/chunks/communityarchive-tweets`) has a
`chunk_text` column but its manifest is a **data-pull record only** (supabase source, row count, filter) —
NO chunker config. A word-length histogram looked inconsistent: reddit-120 p95 = 111 **words** (≈ the 120
**wordpiece** cap), but CA maxes at 120 **words** (≈160 wordpiece). That words-vs-wordpiece gap reads as
"different chunker" and triggered a hold + a reflex to "re-chunk CA to 120-wordpiece to match reddit."

## Resolution (the reflex was superseded)
That reflex was WRONG. `jina_social_pools.py` — the SAME script that built `reddit-jina-pool` — already
defines and built **`ca-jina-pool`**: `communityarchive-tweets` embedded with jina-v5-nano, document-prompt
("Document: "), f16 (N,768), offset 300000. Its manifest matches reddit-jina-pool field-for-field. So the
D768/jina convention is **"each social corpus embedded from its OWN chunk dir"** — the substrate already
MIXES chunkings per corpus (EN base = 500-tok, reddit OOD = 120-wordpiece, CA = tweet-native). Tweets are
just short; embedding them as-is is the intended convention, not a defect. Re-chunking CA to 120-wordpiece
would DIVERGE from ca-jina-pool, not match it.

## Evidence
- Reddit-route byte-verify (CPU, device=cpu, no GPU contention): re-embed `reddit-tldr17-chunked-120`
  rows [300000:300005] with jina-v5-nano `prompt_name="document"` → compare to `reddit-jina-pool[0:5]`.
  **cosine 0.99995–0.99997, max-abs-diff 0.0013–0.0029** (fp16 GPU-half vs CPU-fp32 rounding, not config).
  The jina embed path (model + prompt + chunking) reproduces exactly.
- ca-jina-pool = 500k rows ≥ the 400k a D768-scale OOD tranche needs. No re-embed, no re-chunk.

## Takeaways for the next session
1. Do NOT "normalize" a social corpus to the reddit 120-wordpiece chunking. The convention is per-corpus
   chunk dir + jina-v5-nano document-prompt. Reuse the `*-jina-pool` substrate.
2. The words-vs-wordpiece distribution tell is a real signal of *different* chunking — but "different" is
   EXPECTED across corpora here; it is only a bug when a corpus differs from ITS OWN designated convention.
3. When comparing CA ACROSS spaces, keep the chunking visible: minilm-CA = 120-wordpiece (MiniLM OOD
   battery), jina-CA = tweet-native (ca-jina-pool). Annotated as `_chunking` in the battery output JSONs.
4. `build_ood_tranche.py EVOLBENCH_POOL_OFFSET=300000` maps ca-jina-pool rows back to global
   communityarchive-tweets rows so forensics text resolves correctly.
