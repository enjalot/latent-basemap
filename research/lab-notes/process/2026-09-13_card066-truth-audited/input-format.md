---
title: "When preprocessing changes the question"
description: "A multilingual map also reflects the text that reached its encoder."
series: "Research explorations"
order: 6
tags: [research, explorations]
---

A projection can preserve its input embeddings faithfully and still give a misleading picture of the source corpus. Text preparation sits upstream of both the encoder and the map, so its effects need a separate investigation.

We found heavy spacing and literal token markers in the stored multilingual chunks. In a fixed, uniformly sampled set of 1,200 Chinese chunk rows, 1,119 met our declared heavy-spacing rule: **93.25%**. Across a balanced sample of 24,000 rows from 20 language blocks, 39.57% contained a literal unknown-token marker and 24.04% began with a continuation-token marker.

These are frequencies of specific markers in stored chunks. Without matched original documents, we cannot distinguish markers already present in the source from those introduced by decoding. Short stored chunks are not proven to preserve the original text either. These counts do not estimate semantic damage, and the spacing rule is not equally meaningful across writing systems. The sampled source text remains local; the report publishes derived counts.

## Separating the input problem from the mapping problem

Our controlled CPU re-embedding probe applied a tokenizer round-trip to selected short stored chunks and found changes in Jina embeddings. This measures sensitivity to formatting; it does not measure damage relative to verified original documents or demonstrate better retrieval. A partial inverse of the formatting is useful for diagnosis, but it cannot restore text lost during earlier tokenization. We should compare reproducible raw-text and stored-chunk inputs before attributing all language behavior to the projection model.

The language-arrival experiment still provides evidence about the embeddings it actually used. Its result does not automatically extend to a differently prepared corpus. In the later bounded-movement evaluation, Chinese reception improved while a Vietnamese retention guard failed. Restricting coordinate movement did not resolve that quality loss.

[The growth experiments](/explorations-growing-maps) explain how we measure stability. [The measurement article](/explorations-measuring-quality) explains why encoder-neighbor agreement and human relevance are different targets.
