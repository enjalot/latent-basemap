# Card044 — reading the text behind moving neighbors

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card044-text-inspection/`; [interactive examples](http://gsv.local:5194/neighbor-motion.html).

Nine fixed examples (three each Chinese, Japanese and Vietnamese) and their 135 encoder neighbors were joined to the original stored chunk rows. All 144 embedding identities match the evaluation seal under the original row-wise preprocessing. An independent check repeated the original embedding job's text iterator for 18 rows; all matched, and adjacent-row controls differed. The first join attempt used a different floating-point norm reduction and failed on two rows. Repeating the original axis-1 reduction fixed exact identity without relaxing tolerance; the failed attempt is preserved.

Paraphrase annotations cover the nine queries and 40 cross-language references. Several links have recognizable broad topics: portfolio websites, mobile games, embryo research, depression support, rural development and flood relief. Other links are weaker: mixed entertainment feeds, fruit preparation, or a broad mental-health association across otherwise different accounts. These are qualitative readings of excerpts, not independently labeled semantic relevance or a prevalence estimate.

The default Vietnamese flood-relief example (29828218) has a Chinese neighbor about typhoon/flood relief (17146056). Its Chinese-only relocation lowers B250 and B2000 from 1.0 to 0.9333 while the Vietnamese query is fixed. This illustrates a recognizable topical link affected by reference relocation. It does not establish that every lost encoder neighbor is useful.

An upstream issue emerged: the existing multilingual chunker preserves short input strings, but decodes token IDs for long-document windows. Decoding can insert spaces between CJK characters and replace unknown characters with `[UNK]`. Existing output lacks raw-document IDs and character offsets, so original characters cannot generally be recovered from those chunks. Card045 tests formatting sensitivity; Card046 prepares a prospective original-character slicing utility.

Correction: the initial inspection protocol incorrectly borrowed a 512-token limit. The original Jina job explicitly sliced text to 3,000 characters but did not set a token limit, and its historical effective limit is not recorded. The cached model configuration is 8,192; Card045 separately verifies the current runtime. Source joins are not proof of the historical model-visible token span.

All work used CPU. Builder elapsed wall time was 22.95 s and iterator audit 35.44 s. Full source texts remain local; public records contain paraphrases, hashes and code.
