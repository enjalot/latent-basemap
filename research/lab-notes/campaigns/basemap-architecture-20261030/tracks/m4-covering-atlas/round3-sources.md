# M4 round 3 primary-source ledger

Read October 30, 2026. The campaign [literature map](../../literature-map.md) was checked before this proposal; its multiple-maps t-SNE note remains the existing canonical entry. This round adds a selector mechanism, not another multiple-maps literature capsule. No unpublished peer round-three draft or developing review was read.

## Deep Sets

**Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabas Póczos, Ruslan Salakhutdinov and Alexander J. Smola. “Deep Sets.” 2017. Advances in Neural Information Processing Systems 30 (NIPS 2017).** [Official metadata](https://proceedings.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html); [primary paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf).

Checked §2.2 Theorem 2 and §3.1. The theorem's countable-universe characterization uses `rho(sum_x phi(x))`; the paper separately discusses the restriction to fixed cardinality for its uncountable extension. Section 3 implements per-item transformations, aggregation and a final network, optionally conditioned on metadata. This supports the proposed invariant computation, not the sufficiency of 16-dimensional pooled features, first/second moments or a particular optimizer. Our count-weighted double pooling and fixed spatial tags are new design choices. Paper benchmark scores are not transferred to basemap quality.

## Continuous-set representation limitations

**Edward Wagstaff, Fabian B. Fuchs, Martin Engelcke, Ingmar Posner and Michael A. Osborne. “On the Limitations of Representing Functions on Sets.” 2019. ICML, PMLR 97:6487–6494.** [Official metadata](https://proceedings.mlr.press/v97/wagstaff19a.html); [primary paper](https://proceedings.mlr.press/v97/wagstaff19a/wagstaff19a.pdf).

Checked Definitions 2.1–2.2, Theorem 4.1, its injectivity proof and §4.1. For continuous invariant functions of M scalar elements, continuous sum-decomposition through R^N cannot represent every such function when N<M. The argument forces an injective continuous aggregate on an ordered open domain, contradicting the dimensional restriction. Theorem 4.3 gives a sufficient dimension M in its scalar fixed-size setting. This is a warning against universality claims, not a theorem that our spatially constrained, weighted, side-information model needs exactly 64 channels. The explicit summary collision in our math is the applicable impossibility argument.

## Set Transformer

**Juho Lee, Yoonho Lee, Jungtaek Kim, Adam R. Kosiorek, Seungjin Choi and Yee Whye Teh. “Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks.” 2019. ICML, PMLR 97:3744–3753.** [Official metadata](https://proceedings.mlr.press/v97/lee19d.html); [primary paper](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf).

Checked equations (6)–(12) and §3.4. MAB applies residual multihead attention and a row-wise feedforward block; SAB uses self-attention. ISAB introduces m learned inducing vectors, making the attention work O(nm) instead of O(n²); PMA pools through learned seed queries. The permutation result follows from equivariant encoder blocks and invariant pooling. These mechanisms offer token interactions, but do not recover data discarded before token construction. This proposal therefore chooses a small pooling model and a same-information flattened MLP as the complete mandatory comparison. It does not claim attention is ineffective, nor import the paper's universality proposition as a finite-width guarantee.

## Background checked, without borrowing an unverified theorem

**Pankaj K. Agarwal, Graham Cormode, Zengfeng Huang, Jeff M. Phillips, Zhewei Wei and Ke Yi. “Mergeable Summaries.” 2012. ACM PODS, pp. 23–34. DOI 10.1145/2213556.2213562.** [Primary conference program](https://www.sigmod.org/2012/program_pods.shtml); [author publication record](https://www.cs.ox.ac.uk/people/graham.cormode/pubs/html/AgarwalCormodeHuangPhillipsWeiYi12.html).

The author record's indexed abstract defines mergeability as combining summaries while preserving their size/error guarantees. Direct PDF fetches failed during this round; no detailed quantile/heavy-hitter bound from this paper is used. Our integer counts and moments are proved additive directly, with an explicit overflow cap and a distinct per-record numerical condition. The grid quantiles are frozen producer metadata; they are not maintained by a claimed mergeable quantile algorithm.

## Campaign evidence and limits of attribution

- [R2 revised producer](round2-revised.md), [math](round2-math.md), [revision manifest](round2-revision-manifest.json): exact bank shapes, roles, source-boundary/tie rules, complete controls, cost limits and API provenance. Design closure did not qualify corpus quality, timing or runtime implementation.
- [Navigation contract](../../navigation-contract.md): point/registry/population APIs, revision binding, actual payload and discrete switching. R3 uses these distinctions explicitly.
- [R3 brief](../../round3-brief.md): this is one conditional depth alternative within the same 48-hour campaign, not new entitlement.
- [Current context](../../evidence/context-update-0406.md): supports retaining native 3D as a serious producer control; R3 adds no claim based on unrun fits.
- [Atlas-overlap bound](../../atlas-overlap-bound.md): read as an explicitly conditional coordinator derivation. No bound from it is used to reject a heldout-query/reference architecture or to explain measured headroom.

The oracle-gap identity, fixed-pooling optimality conditions, quantization/overflow arithmetic, replication invariance, summary counterexample and consumer resource counts are our own derivations, with coordinator credit for suggesting the oracle decomposition. They are checked only by bounded scalar fixtures. They are not reported results of the cited papers.
